// q4df2: correctness and speed of the drafter's kernels on its real weights.
//   q4df2 PACK.df2p [TENSOR...]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench.cuh"
#include "df2pack.hpp"
#include "mmv.cuh"
#include "quant.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

__global__ void k_ref(const uint8_t* W, int64_t n_out, int K, const float* x, int T, float* y) {
    const int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    const uint64_t rb = (uint64_t)K / 32 * 34;
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int i = lane; i < K; i += 32)
            acc += (double)q4::q4_elem(q4::T_Q8_0, W + o * rb, i) * x[(int64_t)t * K + i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(int64_t)t * n_out + o] = (float)acc;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4df2 PACK [TENSOR...]\n");
        return 2;
    }
    q4::Df2Pack pack(argv[1]);
    std::vector<std::string> names(argv + 2, argv + argc);
    if (names.empty())
        names = {"fc.weight",
                 "layers.0.self_attn.q_proj.weight",
                 "layers.0.self_attn.k_proj.weight",
                 "layers.0.mlp.gate_proj.weight",
                 "layers.0.mlp.down_proj.weight",
                 "layers.0.attention_conv.kernel_projection.weight",
                 "candidate_selector.hidden_projection.weight"};
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    int failures = 0;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::printf("%-48s %6s %6s %3s %10s %9s %8s %6s\n", "tensor", "rows", "K", "T", "rel err", "us", "GB/s", "%862");
    for (const auto& name : names) {
        const q4::Df2Tensor& t = pack.need(name);
        if (t.dtype != "q8_0") throw std::runtime_error(name + " is not Q8_0");
        const int64_t rows = t.rows;
        const int K = (int)t.cols;
        uint8_t *raw, *W;
        CK(cudaMalloc(&raw, t.bytes));
        CK(cudaMalloc(&W, q4::tiled_q8_bytes(rows, K)));
        CK(cudaMemcpy(raw, pack.data(t), t.bytes, cudaMemcpyHostToDevice));
        q4::tile_q8(raw, rows, K, W, nullptr);
        float *x, *y, *yr;
        CK(cudaMalloc(&x, 16ull * K * 4));
        CK(cudaMalloc(&y, 16ull * rows * 4));
        CK(cudaMalloc(&yr, 16ull * rows * 4));
        q4::QAct a;
        CK(cudaMalloc(&a.frag, q4::qact_frag_bytes(K)));
        CK(cudaMalloc(&a.scale, q4::qact_scale_bytes(K)));
        std::vector<float> hx(16ull * K);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        for (int T : {1, 4, 7, 8, 9}) {
            q4::quantize_act(x, T, K, a, nullptr);
            q4::mmv_q8(W, rows, K, a, y, nullptr);
            k_ref<<<(unsigned)((rows + 7) / 8), 256>>>(raw, rows, K, x, T, yr);
            CK(cudaDeviceSynchronize());
            std::vector<float> h(T * rows), hr(T * rows);
            CK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hr.data(), yr, hr.size() * 4, cudaMemcpyDeviceToHost));
            if (perturb) h[h.size() / 2] = -h[h.size() / 2] + 1.0f;
            double num = 0, den = 0, maxd = 0;
            long bad = 0;
            for (size_t i = 0; i < h.size(); ++i) {
                bad += !std::isfinite(h[i]);
                maxd = std::max(maxd, (double)std::fabs(h[i] - hr[i]));
                num += (double)(h[i] - hr[i]) * (h[i] - hr[i]);
                den += (double)hr[i] * hr[i];
            }
            const double us = q4bench::kernel_us([&](cudaStream_t st) { q4::mmv_q8(W, rows, K, a, y, st); });
            const double gbs = (double)t.bytes / (us * 1e3);
            const double rel = std::sqrt(num / den), rms = std::sqrt(den / (double)h.size());
            const bool ok = bad == 0 && rel <= 1e-4 && maxd <= 1e-3 * rms * 10;
            failures += !ok;
            std::printf("%-48s %6lld %6d %3d %10.2e %9.1f %8.1f %5.0f%%%s\n", name.c_str(), (long long)rows, K, T, rel,
                        us, gbs, 100.0 * gbs / 862.0, ok ? "" : "  FAIL");
        }
        for (void* p : {(void*)raw, (void*)W, (void*)x, (void*)y, (void*)yr, (void*)a.frag, (void*)a.scale})
            cudaFree(p);
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
