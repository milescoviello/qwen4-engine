// q4group: a prompt read in prompt groups (Engine::prefill_group: whole chunks a layer at a time, the host experts
// copied to VRAM once a layer) against the same prompt read chunk by chunk: the last rows' top 32 logits must be the
// same bits and the greedy continuations the same tokens; with the time of both reads. With Q4_PERTURB the grouped
// side's last row is changed, which must fail. Q4_GROUP_ONLY=1 reads the prompt in groups only (for a profiler).
// Then checkpoints taken inside groups (in a chunk, at a chunk's end, at a group's end, in a later group): each one
// restored and read on must give the same bits as a checkpoint saved at its position after a read that stopped there,
// and differ from one 16 tokens later.
//   q4group MODEL.gguf PROMPT.ids [N]   (Q4_EXPERT_VRAM_MIB, Q4_EXPERT_PROFILE and Q4_PREFILL_CHUNKS above 1)
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"

namespace {

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream in(path);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (char& c : s)
        if (c == ',' || c == '[' || c == ']') c = ' ';
    std::istringstream ss(s);
    std::vector<int32_t> v;
    for (int32_t t; ss >> t;) v.push_back(t);
    return v;
}

struct Read {
    double seconds = 0;
    std::vector<float> v;
    std::vector<int32_t> id, greedy;
};

// p[from..to) after the session's position, as groups (group_plan with the snapshot points snaps, relative to from;
// checkpoint ids + i at snaps[i]; each next group's PLE rows prestaged) or as the same chunks one by one, then
// 16-token steps; the rows the last one leaves
int feed(q4::Engine& e, const std::vector<int32_t>& p, size_t from, size_t to, bool grouped,
         const std::vector<int>& snaps = {}, int ids = 100) {
    size_t i = from;
    for (int n;; i += n) {
        std::vector<int> s, id;
        for (size_t k = 0; k < snaps.size(); ++k)
            if (from + snaps[k] > i) s.push_back((int)(from + snaps[k] - i)), id.push_back(ids + (int)k);
        std::vector<int> at(e.group_chunks() + s.size() + 1);
        if ((n = q4::Engine::group_plan(to - i, e.group_chunks(), s.data(), (int)s.size(), at.data())) == 0) break;
        int taken = 0;
        while (taken < (int)s.size() && s[taken] <= n) ++taken;
        if (grouped) {
            e.prefill_group(0, p.data() + i, n, s.data(), id.data(), taken);
            if (i + n < to) e.prestage_group(0, p.data() + i + n, (int)(to - i - n));
        } else
            for (int k = 0; at[k] < n; ++k) e.prefill_chunk(0, p.data() + i + at[k], at[k + 1] - at[k]);
    }
    int T = 16;  // a group's last chunk leaves its last 16 rows
    for (; i < to; i += T) {
        T = (int)std::min<size_t>(16, to - i);
        e.forward_device(p.data() + i, T);
    }
    return T;
}

// the top 32 of the `rows` rows the last feed left and n greedy tokens after its last
void finish(q4::Engine& e, Read& r, int rows, int n) {
    r.v.resize(16 * 32);
    r.id.resize(16 * 32);
    e.topn(r.v.data(), r.id.data());
    int32_t a[16];
    e.argmax(a);
    int32_t tok = a[rows - 1];
    for (int k = 0; k < n; ++k) {
        r.greedy.push_back(tok);
        e.forward_device(&tok, 1);
        e.argmax(&tok);
    }
}

// the prompt in groups (when grouped) or chunks, then 16-token steps; the last rows' top 32; n greedy tokens
Read read(q4::Engine& e, const std::vector<int32_t>& p, bool grouped, int n) {
    Read r;
    e.reset();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    const int rows = feed(e, p, 0, p.size(), grouped);
    cudaDeviceSynchronize();
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    finish(e, r, rows, n);
    return r;
}

bool same(const Read& a, const Read& b) {
    return std::memcmp(a.v.data(), b.v.data(), a.v.size() * sizeof(float)) == 0 && a.id == b.id && a.greedy == b.greedy;
}

// checkpoint `id` restored, the 64 prompt tokens after its position read in steps, n greedy tokens
Read resume(q4::Engine& e, const std::vector<int32_t>& p, int id, int at, int n) {
    Read r;
    e.restore(0, id);
    finish(e, r, feed(e, p, at, at + 64, false), n);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: q4group MODEL.gguf PROMPT.ids [N]\n");
        return 2;
    }
    const std::vector<int32_t> p = read_ids(argv[2]);
    const int n = argc > 3 ? std::atoi(argv[3]) : 64;
    q4::EngineOptions o;
    o.gguf = argv[1];
    q4::expert_options_from_env(o);
    o.max_ctx = (int)((p.size() + n + 64 + 63) / 64 * 64);
    q4::Engine e(o);
    if (e.group_chunks() < 2 || p.size() < (size_t)q4::Engine::kMinChunk) {
        std::printf("needs Q4_PREFILL_CHUNKS above 1 and a prompt of a chunk or more\nFAIL\n");
        return 1;
    }
    if (std::getenv("Q4_GROUP_ONLY") != nullptr) {
        const Read g = read(e, p, true, n);
        std::printf("%zu tokens in groups of up to %d chunks: %.2f s (%.0f tok/s)\n", p.size(), e.group_chunks(),
                    g.seconds, p.size() / g.seconds);
        return 0;
    }
    const Read c = read(e, p, false, n);
    Read g = read(e, p, true, n);
    if (std::getenv("Q4_PERTURB") != nullptr) g.v[15 * 32] += 1.0f;
    const bool same_logits = std::memcmp(c.v.data(), g.v.data(), c.v.size() * sizeof(float)) == 0 && c.id == g.id;
    const bool same_tokens = c.greedy == g.greedy;
    std::printf("%zu tokens: chunks %.2f s (%.0f tok/s), groups of up to %d chunks %.2f s (%.0f tok/s)\n", p.size(),
                c.seconds, p.size() / c.seconds, e.group_chunks(), g.seconds, p.size() / g.seconds);
    std::printf("last 16 rows' top 32: %s; greedy continuation of %d: %s\n", same_logits ? "same bits" : "DIFFERENT", n,
                same_tokens ? "same tokens" : "DIFFERENT");
    bool ok = same_logits && same_tokens;
    // snapshot points: in the first chunk, at a chunk's end, in a chunk of the second group, at the end of a group
    const int G = e.group_chunks(), K = q4::Engine::kChunk;
    std::vector<int> pts = {16 * 13, 2 * K, G * K + K + 16 * 7, 2 * G * K};
    while (!pts.empty() && pts.back() + 64 + 16 > (int)p.size()) pts.pop_back();
    e.reset();  // checkpoint 0 at the start: a reset would drop the others
    e.save(0, 0);
    feed(e, p, 0, p.size(), true, pts);
    for (size_t k = 0; k < pts.size(); ++k) {
        // the same chunks up to the stop (the snapshot points split them), the snapshots into spare ids
        e.restore(0, 0);
        feed(e, p, 0, pts[k], true, pts, 300);
        e.save(0, 200);
        e.restore(0, 0);
        feed(e, p, 0, pts[k] + 16, true, pts, 300);
        e.save(0, 201);
        const Read a = resume(e, p, 100 + (int)k, pts[k], n), b = resume(e, p, 200, pts[k], n);
        const Read c = resume(e, p, 201, pts[k], n);
        const bool good = same(a, b) && !same(a, c);
        std::printf("checkpoint taken in a group at %d: %s as one saved there; %s from one 16 later\n", pts[k],
                    same(a, b) ? "same bits" : "DIFFERENT", same(a, c) ? "SAME" : "different");
        ok = ok && good;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
