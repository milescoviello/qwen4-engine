// q4profile: each layer's experts routed in the greedy steps after each prompt (the prompt read in chunks) counted and
// written as an expert profile (place.hpp); prints each prompt's greedy tokens and the speed of its steps.
//   q4profile MODEL.gguf OUT_PROFILE IDS...
// Q4_PROFILE_STEPS greedy steps after each prompt (256); Q4_EXPERT_VRAM_MIB and Q4_EXPERT_PROFILE place the experts.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"
#include "place.hpp"

static std::vector<int32_t> read_ids(const char* path) {
    std::ifstream in(path);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (char& c : s)
        if (c == ',' || c == '[' || c == ']') c = ' ';
    std::istringstream ss(s);
    std::vector<int32_t> v;
    for (int32_t t; ss >> t;) v.push_back(t);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: q4profile MODEL.gguf OUT_PROFILE IDS...\n");
        return 2;
    }
    const int steps = std::getenv("Q4_PROFILE_STEPS") ? std::atoi(std::getenv("Q4_PROFILE_STEPS")) : 256;
    std::vector<std::vector<int32_t>> prompts;
    size_t longest = 0;
    for (int i = 3; i < argc; ++i) {
        prompts.push_back(read_ids(argv[i]));
        if (prompts.back().empty()) {
            std::fprintf(stderr, "q4profile: no ids in %s\n", argv[i]);
            return 1;
        }
        longest = std::max(longest, prompts.back().size());
    }
    q4::EngineOptions o;
    o.gguf = argv[1];
    o.max_ctx = (int)((longest + steps + 16 + 63) / 64 * 64);
    o.count_experts = true;
    q4::expert_options_from_env(o);
    q4::Engine e(o);
    size_t vfree = 0, vtotal = 0;
    cudaMemGetInfo(&vfree, &vtotal);
    std::printf("VRAM free after load: %zu of %zu MiB\n", vfree >> 20, vtotal >> 20);
    for (size_t i = 0; i < prompts.size(); ++i) {
        const std::vector<int32_t>& p = prompts[i];
        e.reset();
        size_t at = 0;
        for (int n; (n = q4::Engine::chunk_size(p.size() - at)) > 0; at += n) e.prefill_chunk(0, p.data() + at, n);
        int32_t last[16];
        int T = 0;
        if (at == p.size()) {
            e.argmax(last);
            T = 16;
        }
        for (; at < p.size(); at += T) {
            T = (int)std::min<size_t>(16, p.size() - at);
            e.forward_device(p.data() + at, T);
            e.argmax(last);
        }
        int32_t tok = last[T - 1];
        std::vector<int32_t> out{tok};
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 1; s < steps; ++s) {
            e.forward_device(&tok, 1);
            e.argmax(&tok);
            out.push_back(tok);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("prompt %zu: %zu tokens, %d greedy steps at %.1f tok/s\n", i, p.size(), steps - 1,
                    (steps - 1) / sec);
        std::printf("ids:");
        for (int32_t t : out) std::printf(" %d", t);
        std::printf("\n");
    }
    // the time of one step for several window sizes after 16 tokens of the last prompt (the round cost a draft policy
    // weighs)
    e.reset();
    e.forward_device(prompts.back().data(), std::min<int>(16, (int)prompts.back().size()));
    for (int T : {1, 2, 3, 4, 6, 8, 12, 16}) {
        std::vector<double> ms;
        for (int it = 0; it < 12; ++it) {
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            e.verify(prompts.back().data() + it, T);
            cudaDeviceSynchronize();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            e.accept(1);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("window of %2d: %6.2f ms a step (median of 12)\n", T, ms[6]);
    }
    q4::write_profile(argv[2], e.expert_counts(), 40);
    return 0;
}
