// q4df2: correctness and speed of the drafter's kernels on its real weights, as Q8_0 and requantized to IQ4_NL (a pack
// may hold either), alone and as a pair (more than 16 rows).
//   q4df2 PACK.df2p [TENSOR...]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

__global__ void k_ref(int type, const uint8_t* W, int64_t n_out, int K, const float* x, int T, float* y) {
    const int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    const uint64_t rb = (uint64_t)K / 32 * (type == q4::T_Q8_0 ? 34 : 18);
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int i = lane; i < K; i += 32) acc += (double)q4::q4_elem(type, W + o * rb, i) * x[(int64_t)t * K + i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(int64_t)t * n_out + o] = (float)acc;
    }
}

// a Q8_0 matrix as IQ4_NL blocks (scale from the largest value, each value at its nearest code), for the 4-bit path
std::vector<uint8_t> to_iq4nl(const uint8_t* q8, int64_t rows, int K) {
    static const float kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::vector<uint8_t> out((size_t)rows * K / 32 * 18);
    const uint64_t rb = (uint64_t)K / 32 * 34;
    for (int64_t r = 0; r < rows; ++r)
        for (int b = 0; b < K / 32; ++b) {
            float x[32], mx = 0.0f;
            for (int j = 0; j < 32; ++j) {
                x[j] = q4::q4_elem(q4::T_Q8_0, q8 + r * rb, b * 32 + j);
                if (std::fabs(x[j]) > std::fabs(mx)) mx = x[j];
            }
            const float d = mx / kv[0];
            uint8_t* o = out.data() + ((size_t)r * (K / 32) + b) * 18;
            const __half h = __float2half(d);
            std::memcpy(o, &h, 2);
            for (int j = 0; j < 16; ++j) {
                uint8_t q[2];
                for (int k = 0; k < 2; ++k) {
                    const float v = d != 0.0f ? x[j + 16 * k] / d : 0.0f;
                    int best = 0;
                    for (int c = 1; c < 16; ++c)
                        if (std::fabs(v - kv[c]) < std::fabs(v - kv[best])) best = c;
                    q[k] = (uint8_t)best;
                }
                o[2 + j] = (uint8_t)(q[0] | (q[1] << 4));
            }
        }
    return out;
}

double rel_err(const std::vector<float>& h, const std::vector<float>& hr, double* maxd, long* bad) {
    double num = 0, den = 0;
    for (size_t i = 0; i < h.size(); ++i) {
        *bad += !std::isfinite(h[i]);
        *maxd = std::max(*maxd, (double)std::fabs(h[i] - hr[i]));
        num += (double)(h[i] - hr[i]) * (h[i] - hr[i]);
        den += (double)hr[i] * hr[i];
    }
    return std::sqrt(num / den);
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
    std::printf("%-48s %-6s %6s %6s %3s %10s %9s %8s %6s\n", "tensor", "format", "rows", "K", "T", "rel err", "us",
                "GB/s", "%862");
    for (const auto& name : names) {
        const q4::Df2Tensor& t = pack.need(name);
        if (t.dtype != "q8_0") throw std::runtime_error(name + " is not Q8_0");
        const int64_t rows = t.rows;
        const int K = (int)t.cols;
        const std::vector<uint8_t> nl = to_iq4nl(pack.data(t), rows, K);
        for (const bool four : {false, true}) {
            const int type = four ? q4::T_IQ4_NL : q4::T_Q8_0;
            const size_t bytes = four ? nl.size() : t.bytes;
            uint8_t *raw, *W;
            CK(cudaMalloc(&raw, bytes));
            CK(cudaMalloc(&W, four ? q4::tiled_iq4nl_bytes(rows, K) : q4::tiled_q8_bytes(rows, K)));
            CK(cudaMemcpy(raw, four ? nl.data() : pack.data(t), bytes, cudaMemcpyHostToDevice));
            (four ? q4::tile_iq4nl : q4::tile_q8)(raw, rows, K, W, nullptr);
            const auto mv = four ? q4::mmv_iq4nl : q4::mmv_q8;
            const auto pair = four ? q4::mmv_iq4nl_pair : q4::mmv_q8_pair;
            float *x, *y, *yr;
            CK(cudaMalloc(&x, 32ull * K * 4));
            CK(cudaMalloc(&y, 32ull * rows * 4));
            CK(cudaMalloc(&yr, 32ull * rows * 4));
            q4::QAct a, b;
            for (q4::QAct* q : {&a, &b}) {
                CK(cudaMalloc(&q->frag, q4::qact_frag_bytes(K)));
                CK(cudaMalloc(&q->scale, q4::qact_scale_bytes(K)));
            }
            std::vector<float> hx(32ull * K);
            for (auto& v : hx) v = nd(rng);
            CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            // T rows alone (T <= 16), or 16 then T - 16 as a pair (T > 16)
            for (int T : {1, 4, 7, 8, 9, 17, 25}) {
                q4::quantize_act(x, std::min(T, 16), K, a, nullptr);
                if (T > 16) {
                    q4::quantize_act(x + 16ull * K, T - 16, K, b, nullptr);
                    pair(W, rows, K, a, b, y, y + 16ull * rows, nullptr);
                } else {
                    mv(W, rows, K, a, y, nullptr);
                }
                k_ref<<<(unsigned)((rows + 7) / 8), 256>>>(type, raw, rows, K, x, T, yr);
                CK(cudaDeviceSynchronize());
                std::vector<float> h(T * rows), hr(T * rows);
                CK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hr.data(), yr, hr.size() * 4, cudaMemcpyDeviceToHost));
                if (perturb) h[h.size() / 2] = -h[h.size() / 2] + 1.0f;
                double maxd = 0;
                long bad = 0;
                const double rel = rel_err(h, hr, &maxd, &bad);
                double rms = 0;
                for (float v : hr) rms += (double)v * v;
                rms = std::sqrt(rms / (double)hr.size());
                const double us = q4bench::kernel_us([&](cudaStream_t st) {
                    if (T > 16)
                        pair(W, rows, K, a, b, y, y + 16ull * rows, st);
                    else
                        mv(W, rows, K, a, y, st);
                });
                const double gbs = (double)bytes / (us * 1e3);
                const bool ok = bad == 0 && rel <= 1e-4 && maxd <= 1e-3 * rms * 10;
                failures += !ok;
                std::printf("%-48s %-6s %6lld %6d %3d %10.2e %9.1f %8.1f %5.0f%%%s\n", name.c_str(),
                            four ? "iq4_nl" : "q8_0", (long long)rows, K, T, rel, us, gbs, 100.0 * gbs / 862.0,
                            ok ? "" : "  FAIL");
            }
            for (void* p : {(void*)raw, (void*)W, (void*)x, (void*)y, (void*)yr, (void*)a.frag, (void*)a.scale,
                            (void*)b.frag, (void*)b.scale})
                cudaFree(p);
        }
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
