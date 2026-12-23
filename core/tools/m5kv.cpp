// m5kv - Mistral 5's attention caches growing with the conversation. With the same experts in VRAM, a session whose
// caches grow 1,024 positions at a time (in a prompt, in decoding, shrunk while idle and grown again) holds the same
// states and cells as one mapped for its whole window. Growing 8,192 at a time takes VRAM from the resident experts
// (more of them then run on the CPU, equal to the GPU's to rounding): the same greedy tokens, the slots back once the
// caches shrink, a parked session unparked into smaller caches as it was, and unparks that grow the caches safe from
// the idle watcher. Prompts: fixed pseudo-random ordinary tokens. Q4_PERTURB changes one prompt token of the growing
// sessions.
//   m5kv CHECKPOINT_DIR PARK_FILE
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "m5/engine.hpp"

static int fails = 0;
static void report(const std::string& what, bool ok) {
    std::printf("%-56s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

static std::vector<int32_t> ids(int n, uint32_t x) {
    std::vector<int32_t> v(n);
    for (int32_t& t : v) x = x * 1664525u + 1013904223u, t = 1000 + int32_t(x % 100000u);
    return v;
}

struct Run {
    std::vector<int32_t> toks;
    uint64_t hash = 0;
};

// a prompt of n tokens, then decoding m (past the first block), n more read, 16 decoded
static Run run(m5::Engine& e, int n, int m, bool perturb) {
    Run r;
    std::vector<int32_t> a = ids(n, 7), b = ids(n + n / 8, 11);
    if (perturb) a[n / 2] += 1;
    auto decode = [&](int t, int k) {
        for (int i = 0; i < k; ++i) r.toks.push_back(t = e.feed(&t, 1));
        return t;
    };
    int t = decode(e.feed(a.data(), int(a.size())), m);
    e.feed(&t, 1);
    decode(e.feed(b.data(), int(b.size())), 16);
    r.hash = e.state_hash();
    return r;
}

static m5::Options opts(const char* dir, int ctx, int step) {
    m5::Options o;
    o.dir = dir;
    o.ctx = ctx;
    o.kv_step = step;
    o.kv_idle_s = 1;
    return o;
}

static void idle(m5::Engine& e) {
    e.reset();
    std::this_thread::sleep_for(std::chrono::seconds(3));
}

// 1,024 a time within one granule a cache: no expert slot moves, so the states match bit for bit
static void same_experts(const char* dir, bool perturb) {
    Run whole[2], grown[2];
    {
        m5::Engine e(opts(dir, 4096, 4096));
        whole[0] = run(e, 1000, 40, false);
        idle(e);
        whole[1] = run(e, 1000, 40, false);
    }
    m5::Engine e(opts(dir, 4096, 1024));
    grown[0] = run(e, 1000, 40, perturb);
    report("grown 1,024 at a time: the same tokens", grown[0].toks == whole[0].toks);
    report("grown 1,024 at a time: the same states and cells", grown[0].hash == whole[0].hash);
    idle(e);
    grown[1] = run(e, 1000, 40, perturb);
    report("shrunk while idle, grown again: the same tokens", grown[1].toks == whole[1].toks);
    report("shrunk while idle, grown again: the same states and cells", grown[1].hash == whole[1].hash);
}

// 8,192 a time: the caches take resident expert slots as they grow and give them back when they shrink
static void slots_move(const char* dir, const char* park, bool perturb) {
    Run whole, grown;
    {
        m5::Engine e(opts(dir, 32768, 32768));
        whole = run(e, 8000, 200, false);
    }
    {
        m5::Engine e(opts(dir, 32768, 8192));
        const int start = e.resident_experts();
        grown = run(e, 8000, 200, perturb);
        const int grown_to = e.resident_experts();
        report("grown 8,192 at a time: the same tokens", grown.toks == whole.toks);
        report("grown 8,192 at a time: slots taken from the experts (" + std::to_string(start - grown_to) + ")",
               grown_to < start);
        e.save(1);
        e.park({1}, {grown.toks.back()}, park);
        idle(e);
        report("shrunk while idle: the slots back", e.resident_experts() == start);
    }
    m5::Engine e(opts(dir, 32768, 8192));
    e.unpark(park, 1 << 30, {1});
    report("unparked into smaller caches: the states as parked", e.state_hash() == grown.hash);
}

// unparks that grow the caches while the idle watcher runs every millisecond and finds the session idle at once (it
// shrinks idle caches to what the session holds, which is nothing until an unpark ends): the states as parked
static void unpark_beside_watcher(const char* dir, const char* park) {
    m5::Options o = opts(dir, 32768, 8192);
    o.kv_idle_s = 0;
    o.watch_ms = 1;
    m5::Engine e(o);
    const std::vector<int32_t> a = ids(9000, 5);
    e.feed(a.data(), int(a.size()));
    e.save(1);
    const uint64_t h = e.state_hash();
    e.park({1}, {a.back()}, park);
    int same = 0;
    for (int i = 0; i < 4; ++i) {
        e.reset();
        e.unpark(park, 1 << 30, {1});
        same += e.state_hash() == h;
    }
    report("unparked 4 times beside a busy idle watcher: the states as parked (" + std::to_string(same) + ")",
           same == 4);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: m5kv CHECKPOINT_DIR PARK_FILE\n");
        return 2;
    }
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    try {
        same_experts(argv[1], perturb);
        slots_move(argv[1], argv[2], perturb);
        unpark_beside_watcher(argv[1], argv[2]);
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5kv: %s\n", x.what());
        return 1;
    }
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
