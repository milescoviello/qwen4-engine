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

int feed(q4::Engine& e, const std::vector<int32_t>& p, bool grouped) {
    size_t i = 0;
    for (int n; (n = q4::Engine::group_size(p.size() - i, e.group_chunks())) > 0; i += n) {
        if (grouped) {
            e.prefill_group(0, p.data() + i, n);
            continue;
        }
        for (int k = 0; k < n; k += q4::Engine::kChunk)
            e.prefill_chunk(0, p.data() + i + k, std::min(q4::Engine::kChunk, n - k));
    }
    int rows = 16;
    for (; i < p.size(); i += rows) {
        rows = (int)std::min<size_t>(16, p.size() - i);
        e.forward_device(p.data() + i, rows);
    }
    return rows;
}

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

Read read(q4::Engine& e, const std::vector<int32_t>& p, bool grouped, int n) {
    Read r;
    e.reset();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    const int rows = feed(e, p, grouped);
    cudaDeviceSynchronize();
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    finish(e, r, rows, n);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(
            stderr,
            "usage: q4group MODEL.gguf PROMPT.ids [N]\n"
            "The prompt in prompt groups against the same prompt in single chunks: the same bits, the same N\n"
            "greedy tokens. Needs Q4_EXPERT_VRAM_MIB and Q4_PREFILL_CHUNKS above 1; Q4_GROUP_ONLY=1 times the\n"
            "groups alone.\n");
        return 2;
    }
    const std::vector<int32_t> p = read_ids(argv[2]);
    const int n = argc > 3 ? std::atoi(argv[3]) : 64;
    q4::EngineOptions o;
    o.gguf = argv[1];
    q4::engine_options_from_env(o);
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
    const bool ok = same_logits && same_tokens;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
