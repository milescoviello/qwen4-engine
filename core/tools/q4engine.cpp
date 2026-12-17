// q4engine: the fast path on an id file in windows of W tokens, against the oracle's logits (KL, argmax), then the
// time of one window step for several window sizes.
//   q4engine MODEL.gguf IDS ORACLE_DIR [W]
// With Q4_ORACLE_FROM=N the oracle's logits start at position N (q4oracle's option of the same name) and only
// positions from N are compared. With Q4_LOGITS_OUT=FILE and ORACLE_DIR "-" the engine's own logits of those positions
// go to FILE (float32 rows, as the oracle's), a reference for another model file or overlay. Q4_HITS_OUT=FILE: the
// tokens routed to each (layer, expert) over the run, uint32 [layer][expert].
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"

static std::vector<float> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const size_t n = (size_t)f.tellg() / 4;
    f.seekg(0);
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: q4engine MODEL.gguf IDS ORACLE_DIR [W]\n");
        return 2;
    }
    std::vector<int32_t> toks;
    {
        std::ifstream in(argv[2]);
        std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (char& c : s)
            if (c == ',') c = ' ';
        std::istringstream ss(s);
        int v;
        while (ss >> v) toks.push_back(v);
    }
    const int W = argc > 4 ? std::atoi(argv[4]) : 1;
    const char* out_path = std::getenv("Q4_LOGITS_OUT");
    const bool write = std::string(argv[3]) == "-";
    if (write != (out_path != nullptr)) {
        std::fprintf(stderr, "FAIL: Q4_LOGITS_OUT goes with ORACLE_DIR \"-\"\n");
        return 2;
    }
    const std::vector<float> ol = write ? std::vector<float>{} : load(std::string(argv[3]) + "/logits.f32");
    const int from = std::getenv("Q4_ORACLE_FROM") ? std::atoi(std::getenv("Q4_ORACLE_FROM")) : 0;
    q4::EngineOptions o;
    o.gguf = argv[1];
    o.max_ctx = std::max(2048, ((int)toks.size() + 16 + 63) / 64 * 64);
    q4::Engine e(o);
    const int V = e.n_vocab(), N = (int)toks.size(), NC = N - from;
    if (from < 0 || NC < 1 || (!write && ol.size() < (size_t)V * NC)) {
        std::fprintf(stderr, "FAIL: oracle logits missing\n");
        return 1;
    }
    std::FILE* out = write ? std::fopen(out_path, "wb") : nullptr;
    if (write && out == nullptr) {
        std::fprintf(stderr, "FAIL: cannot write %s\n", out_path);
        return 1;
    }
    std::vector<float> lg((size_t)16 * V);
    double kl_sum = 0;
    int agree = 0;
    long bad = 0;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    int argmax_diff = 0;
    for (int p = 0; p < N; p += W) {
        const int T = std::min(W, N - p);
        e.forward(toks.data() + p, T, lg.data());
        int32_t dev[16];
        e.argmax(dev);
        for (int t = 0; t < T; ++t) {
            float* a = lg.data() + (size_t)t * V;
            argmax_diff += dev[t] != (int32_t)(std::max_element(a, a + V) - a);
            if (p + t < from) continue;
            if (write) {
                if (std::fwrite(a, 4, V, out) != (size_t)V) {
                    std::fprintf(stderr, "FAIL: write to %s\n", out_path);
                    return 1;
                }
                continue;
            }
            const float* r = ol.data() + (size_t)(p + t - from) * V;
            if (perturb)
                for (int i = 0; i < V; ++i) a[i] += 3.0f * std::sin(0.37f * i + p + t);
            int ia = 0, ib = 0;
            for (int i = 0; i < V; ++i) {
                bad += !std::isfinite(a[i]);
                if (a[i] > a[ia]) ia = i;
                if (r[i] > r[ib]) ib = i;
            }
            double zo = 0, zu = 0;
            for (int i = 0; i < V; ++i) {
                zo += std::exp((double)r[i] - r[ib]);
                zu += std::exp((double)a[i] - a[ia]);
            }
            double kl = 0;
            for (int i = 0; i < V; ++i) {
                const double lo = r[i] - r[ib] - std::log(zo), lu = a[i] - a[ia] - std::log(zu);
                kl += std::exp(lo) * (lo - lu);
            }
            kl_sum += kl;
            agree += ia == ib;
        }
    }
    if (const char* hp = std::getenv("Q4_HITS_OUT")) {  // tokens routed to each (layer, expert), uint32
        const std::vector<uint32_t> h = e.expert_hits();
        std::FILE* hf = std::fopen(hp, "wb");
        if (hf == nullptr || std::fwrite(h.data(), 4, h.size(), hf) != h.size()) {
            std::fprintf(stderr, "FAIL: write to %s\n", hp);
            return 1;
        }
        std::fclose(hf);
    }
    if (write) {
        std::fclose(out);
        std::printf("wrote %d rows of logits to %s\n", NC, out_path);
        return 0;
    }
    const double kl = kl_sum / NC;
    // the oracle keeps full-precision K/V; the engine's NVFP4 cache (the trained format) alone moves llama.cpp's own
    // logits by KL 0.026 (f16 against NVFP4 K/V, oracle/long.ids), so the gate is KL first, argmax loosely: 80% (on
    // 32 rows one near-tie is 3%; the long-context run holds about 92% over 1,706 rows)
    const bool ok = bad == 0 && agree >= 0.8 * NC && kl <= 0.04 && argmax_diff == 0;
    std::printf("device argmax differs from the logits' argmax at %d of %d rows\n", argmax_diff, N);
    std::printf("window %d: argmax agreement %d / %d, mean KL(oracle||engine) %.5f, non-finite %ld\n", W, agree, NC, kl,
                bad);
    // one step per window size, after the prompt (all positions accepted)
    for (int T : {1, 4, 8, 9, 16}) {
        e.reset();
        e.forward(toks.data(), 16, lg.data());
        std::vector<double> ms, gpu;
        for (int it = 0; it < 24; ++it) {
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            e.forward_device(toks.data() + it % 16, T);
            cudaDeviceSynchronize();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            gpu.push_back(e.last_gpu_ms());
        }
        std::sort(ms.begin(), ms.end());
        std::sort(gpu.begin(), gpu.end());
        std::printf("step T=%2d: %7.2f ms GPU, %7.2f ms with the host gather (medians of 24)\n", T, gpu[12], ms[12]);
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
