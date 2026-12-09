// q4bf16: correctness and speed of the BF16 tensor-core matmul on real weights.
//   q4bf16 MODEL.gguf [TENSOR...]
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
#include "mmb.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

__global__ void k_ref(const uint16_t* W, int64_t rows, int K, const float* x, int T, float* y) {
    const int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (o >= rows) return;
    const int lane = threadIdx.x & 31;
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int i = lane; i < K; i += 32)
            acc += (double)__uint_as_float((uint32_t)W[o * K + i] << 16) * x[(int64_t)t * K + i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(int64_t)t * rows + o] = (float)acc;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4bf16 MODEL.gguf [TENSOR...]\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    std::vector<std::string> names(argv + 2, argv + argc);
    if (names.empty())
        names = {"blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight", "output_hc_down.weight",
                 "blk.0.ssm_beta_alpha.weight", "blk.3.indexer.q_proj.weight"};
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    const double max_rel = std::getenv("Q4_MAX_REL") ? std::atof(std::getenv("Q4_MAX_REL")) : 1e-4;
    int failures = 0;
    constexpr size_t kFlushBytes = 256ull << 20;
    void* flush;
    CK(cudaMalloc(&flush, kFlushBytes));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::printf("%-34s %6s %6s %3s %10s %9s %8s %6s\n", "tensor", "rows", "K", "T", "rel err", "us", "GB/s", "%862");
    for (const auto& name : names) {
        const q4::TensorInfo& t = f.need(name);
        if (t.type != q4::TensorType::BF16) {
            std::printf("%s is not BF16\n", name.c_str());
            ++failures;
            continue;
        }
        const int K = (int)t.shape[0];
        const int64_t rows = t.shape.size() > 1 ? t.shape[1] : 1;
        uint16_t* W;
        CK(cudaMalloc(&W, t.bytes));
        CK(cudaMemcpy(W, f.data(t), t.bytes, cudaMemcpyHostToDevice));
        float *x, *y, *yr, *scr;
        CK(cudaMalloc(&x, 16ull * K * 4));
        CK(cudaMalloc(&y, 16ull * rows * 4));
        CK(cudaMalloc(&yr, 16ull * rows * 4));
        CK(cudaMalloc(&scr, q4::mmb_scratch_floats(rows, K) * 4));
        q4::BAct a;
        CK(cudaMalloc(&a.frag, q4::bact_bytes(K)));
        std::vector<float> hx(16ull * K);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        for (int T : {1, 4, 8, 9, 16}) {
            q4::prep_bf16(x, T, K, a, nullptr);
            q4::mmv_bf16(W, rows, K, a, y, scr, nullptr);
            k_ref<<<(unsigned)((rows + 7) / 8), 256>>>(W, rows, K, x, T, yr);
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
            const int iters = 20;
            std::vector<cudaEvent_t> ev(2 * iters);
            for (auto& e : ev) cudaEventCreate(&e);
            for (int it = 0; it < iters; ++it) {
                CK(cudaMemsetAsync(flush, it & 0xFF, kFlushBytes));
                cudaEventRecord(ev[2 * it]);
                q4::prep_bf16(x, T, K, a, nullptr);
                q4::mmv_bf16(W, rows, K, a, y, scr, nullptr);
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
            failures += !ok;
            std::printf("%-34s %6lld %6d %3d %10.2e %9.1f %8.1f %5.0f%%%s\n", name.c_str(), (long long)rows, K, T, rel,
                        us, gbs, 100.0 * gbs / 862.0, ok ? "" : "  FAIL");
        }
        cudaFree(W);
        cudaFree(x);
        cudaFree(y);
        cudaFree(yr);
        cudaFree(scr);
        cudaFree(a.frag);
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
