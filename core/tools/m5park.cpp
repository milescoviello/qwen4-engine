// m5park - a Mistral 5 session parked to a file and back: the same recurrent states, attention cells and tokens at
// each checkpoint, the earlier checkpoint when asked for less, and the same next token as a session never parked.
// The prompt: 600 fixed pseudo-random ordinary tokens. Q4_PERTURB flips a byte of the file before it is read back.
//   m5park CHECKPOINT_DIR PARK_FILE
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "m5/engine.hpp"

static int fails = 0;
static void report(const char* what, bool ok) {
    std::printf("%-46s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

static std::vector<int32_t> prompt_ids() {
    std::vector<int32_t> ids(600);
    uint32_t x = 12345;
    for (int32_t& t : ids) x = x * 1664525u + 1013904223u, t = 1000 + int32_t(x % 100000u);
    return ids;
}

static void flip_last_byte(const char* path) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(-1, std::ios::end);
    char c = 0;
    f.read(&c, 1);
    c ^= 0x40;
    f.seekp(-1, std::ios::end);
    f.write(&c, 1);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: m5park CHECKPOINT_DIR PARK_FILE\n");
        return 2;
    }
    try {
        const std::vector<int32_t> ids = prompt_ids();
        const int n = int(ids.size()), p1 = n / 3, p2 = 2 * n / 3;
        m5::Options o;
        o.dir = argv[1];
        o.ctx = 8192;
        m5::Engine e(o);
        e.feed(ids.data(), p1);
        e.save(1);
        const uint64_t h1 = e.state_hash();
        e.feed(ids.data() + p1, p2 - p1);
        e.save(2);
        const uint64_t h2 = e.state_hash();
        const int next = e.feed(ids.data() + p2, n - p2);  // the session never parked
        e.restore(2);
        e.park({1, 2}, {ids[p1], ids[p2]}, argv[2]);
        if (std::getenv("Q4_PERTURB")) flip_last_byte(argv[2]);
        e.feed(ids.data(), n / 2);  // the session reads something else meanwhile
        e.reset();
        auto u = e.unpark(argv[2], 1 << 30, {1, 2});
        report("unpark: the furthest checkpoint", u.position == p2 && u.which == 1 && u.pending[1] == ids[p2]);
        report("unpark: states, cells and tokens as parked", e.state_hash() == h2);
        report("unpark: the same next token as never parked", e.feed(ids.data() + p2, n - p2) == next);
        e.restore(1);
        report("unpark: the earlier checkpoint kept", e.position() == p1 && e.state_hash() == h1);
        u = e.unpark(argv[2], p1 + 1, {1, 2});
        report("unpark to less: the earlier checkpoint", u.position == p1 && e.state_hash() == h1);
        report("unpark to less: the later one dropped", e.has_checkpoint(1) && !e.has_checkpoint(2));
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5park: %s\n", x.what());
        return 1;
    }
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
