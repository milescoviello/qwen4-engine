// q4group: a prompt read in prompt groups (Engine::prefill_group: whole chunks a layer at a time, the host experts
// copied to VRAM once a layer) against the same prompt read chunk by chunk: the last rows' top 32 logits must be the
// same bits and the greedy continuations the same tokens; with the time of both reads. With Q4_PERTURB the grouped
// side's last row is changed, which must fail. Q4_GROUP_ONLY=1 reads the prompt in groups only (for a profiler).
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

// the prompt in groups (when grouped) or chunks, then 16-token steps; the last rows' top 32; n greedy tokens
Read read(q4::Engine& e, const std::vector<int32_t>& p, bool grouped, int n) {
    constexpr int K = q4::Engine::kChunk;
    Read r;
    e.reset();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    size_t i = 0;
    for (int g; grouped && (g = std::min<int>(e.group_chunks(), (int)((p.size() - i) / K))) >= 2; i += (size_t)g * K)
        e.prefill_group(0, p.data() + i, g * K);
    for (int C; (C = q4::Engine::chunk_size(p.size() - i)) > 0; i += C) e.prefill_chunk(0, p.data() + i, C);
    for (int T; i < p.size(); i += T) {
        T = (int)std::min<size_t>(16, p.size() - i);
        e.forward_device(p.data() + i, T);
    }
    r.v.resize(16 * 32);
    r.id.resize(16 * 32);
    e.topn(r.v.data(), r.id.data());
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int32_t a[16];
    e.argmax(a);
    int32_t tok = a[15];
    for (int k = 0; k < n; ++k) {
        r.greedy.push_back(tok);
        e.forward_device(&tok, 1);
        e.argmax(&tok);
    }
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
    if (e.group_chunks() < 2 || p.size() < 2 * (size_t)q4::Engine::kChunk) {
        std::printf("needs Q4_PREFILL_CHUNKS above 1 and a prompt of two chunks or more\nFAIL\n");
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
    const bool ok = same_logits && same_tokens;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
