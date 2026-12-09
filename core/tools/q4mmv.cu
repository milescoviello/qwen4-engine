// q4mmv: correctness and speed of the IQ4_XS tensor-core matmul on real weights.
//   q4mmv MODEL.gguf [TENSOR]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "mmv.cuh"
#include "quant.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

__global__ void k_ref(const uint8_t* W, int64_t n_out, int K, uint64_t rb, const float* x, int T, float* y) {
    const int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int i = lane; i < K; i += 32)
            acc += (double)q4::q4_elem(q4::T_IQ4_XS, W + o * rb, i) * x[(int64_t)t * K + i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(int64_t)t * n_out + o] = (float)acc;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4mmv MODEL.gguf [TENSOR...]\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    std::vector<std::string> names;
    for (int i = 2; i < argc; ++i) names.push_back(argv[i]);
    if (names.empty()) names = {"blk.0.ffn_gate_exps.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight"};
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    const double max_rel = std::getenv("Q4_MAX_REL") ? std::atof(std::getenv("Q4_MAX_REL")) : 1e-4;
    int failures = 0;
    constexpr size_t kFlushBytes = 256ull << 20;
    void* flush;
    CK(cudaMalloc(&flush, kFlushBytes));
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::printf("%-28s %8s %6s %3s %10s %10s %8s %6s\n", "tensor", "rows", "K", "T", "rel err", "us", "GB/s", "%862");
    for (const auto& name : names) {
        const q4::TensorInfo& t = f.need(name);
        if (t.type != q4::TensorType::IQ4_XS) {
            std::printf("%s is not IQ4_XS\n", name.c_str());
            continue;
        }
        const int K = (int)t.shape[0];
        int64_t n_out = 1;
        for (size_t d = 1; d < t.shape.size(); ++d) n_out *= t.shape[d];
        const uint64_t rb = (uint64_t)(K / 256) * 136;
        uint8_t* W;
        CK(cudaMalloc(&W, t.bytes));
        CK(cudaMemcpy(W, f.data(t), t.bytes, cudaMemcpyHostToDevice));
        uint8_t* Wt;
        CK(cudaMalloc(&Wt, q4::tiled_iq4xs_bytes(n_out, K)));
        q4::tile_iq4xs(W, n_out, K, Wt, nullptr);
        float *x, *y, *yr;
        CK(cudaMalloc(&x, 16 * (size_t)K * 4));
        CK(cudaMalloc(&y, 16 * (size_t)n_out * 4));
        CK(cudaMalloc(&yr, 16 * (size_t)n_out * 4));
        q4::QAct a;
        CK(cudaMalloc(&a.frag, q4::qact_frag_bytes(K)));
        CK(cudaMalloc(&a.scale, q4::qact_scale_bytes(K)));
        std::vector<float> hx(16 * (size_t)K);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        for (int T : {1, 4, 8, 9, 16}) {
            {
                q4::quantize_act(x, T, K, a, nullptr);
                q4::mmv_iq4xs(Wt, n_out, K, a, y, nullptr);
                k_ref<<<(unsigned)((n_out + 7) / 8), 256>>>(W, n_out, K, rb, x, T, yr);
                CK(cudaDeviceSynchronize());
                std::vector<float> h(T * (size_t)n_out), hr(T * (size_t)n_out);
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
                // every timed run starts with the weights out of the 64 MiB L2, as in a real step
                const int iters = 20;
                std::vector<cudaEvent_t> ev(2 * iters);
                for (auto& e : ev) cudaEventCreate(&e);
                for (int it = 0; it < iters; ++it) {
                    CK(cudaMemsetAsync(flush, it & 0xFF, kFlushBytes));
                    cudaEventRecord(ev[2 * it]);
                    q4::quantize_act(x, T, K, a, nullptr);
                    q4::mmv_iq4xs(Wt, n_out, K, a, y, nullptr);
                    cudaEventRecord(ev[2 * it + 1]);
                }
                CK(cudaDeviceSynchronize());
                float ms = 0;
                for (int it = 0; it < iters; ++it) {
                    float m1 = 0;
                    cudaEventElapsedTime(&m1, ev[2 * it], ev[2 * it + 1]);
                    ms += m1;
                }
                for (auto& e : ev) cudaEventDestroy(e);
                const double us = 1000.0 * ms / iters, gbs = (double)t.bytes / (us * 1e3);
                const double rel = std::sqrt(num / den), rms = std::sqrt(den / (double)h.size());
                const bool ok = bad == 0 && rel <= max_rel && maxd <= 1e-3 * rms;
                if (!ok) ++failures;
                std::printf("%-28s %8lld %6d %3d %10.2e %10.1f %8.1f %5.0f%%%s\n", name.c_str(), (long long)n_out, K, T,
                            rel, us, gbs, 100.0 * gbs / 862.0, ok ? "" : "  FAIL");
            }
        }
        cudaFree(W);
        cudaFree(Wt);
        cudaFree(x);
        cudaFree(y);
        cudaFree(yr);
        cudaFree(a.frag);
        cudaFree(a.scale);
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
