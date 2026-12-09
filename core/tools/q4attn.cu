// q4attn: the window's attention over the cache against a double-precision reference on random q, K, V, at cache
// lengths that span many chunks; then its speed.
//   q4attn
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "bench.cuh"
#include "ops.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

using namespace q4::geo;

int main() {
    constexpr int maxc = 2048;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> K((size_t)maxc * AKV * AD), V(K.size()), Q(16ull * AH * 2 * AD);
    for (auto* v : {&K, &V, &Q})
        for (auto& x : *v) x = nd(rng);
    float *dK, *dV, *dQ, *dO, *dP;
    int* dpos;
    CK(cudaMalloc(&dK, K.size() * 4));
    CK(cudaMalloc(&dV, V.size() * 4));
    CK(cudaMalloc(&dQ, Q.size() * 4));
    CK(cudaMalloc(&dO, 16ull * AH * AD * 4));
    CK(cudaMalloc(&dP, q4::attn_part_floats(maxc) * 4));
    CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice));
    int failures = 0;
    std::printf("%5s %3s %10s %9s %8s\n", "cells", "T", "rel err", "us", "GB/s");
    for (int pos : {0, 20, 40, 100, 500, 1500, maxc - 16})
        for (int T : {1, 4, 9, 16}) {
            CK(cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice));
            q4::op_attention(dQ, dK, dV, dpos, maxc, T, dP, dO, nullptr);
            std::vector<float> O(16ull * AH * AD);
            CK(cudaMemcpy(O.data(), dO, O.size() * 4, cudaMemcpyDeviceToHost));
            if (perturb) O[5] += 1.0f;
            double num = 0, den = 0;
            long bad = 0;
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < AH; ++h) {
                    const int kvh = h / (AH / AKV), n = pos + t + 1;
                    const float* q = &Q[((size_t)t * AH + h) * 2 * AD];
                    std::vector<double> sc(n);
                    double m = -1e300;
                    for (int c = 0; c < n; ++c) {
                        double a = 0;
                        for (int d = 0; d < AD; ++d) a += q[d] * (double)K[((size_t)c * AKV + kvh) * AD + d];
                        sc[c] = a / std::sqrt((double)AD);
                        m = std::max(m, sc[c]);
                    }
                    double z = 0;
                    for (auto& x : sc) z += (x = std::exp(x - m));
                    for (int d = 0; d < AD; ++d) {
                        double o = 0;
                        for (int c = 0; c < n; ++c) o += sc[c] * V[((size_t)c * AKV + kvh) * AD + d];
                        o = o / z / (1.0 + std::exp(-(double)q[AD + d]));
                        const float g = O[((size_t)t * AH + h) * AD + d];
                        bad += !std::isfinite(g);
                        num += (g - o) * (g - o);
                        den += o * o;
                    }
                }
            const double rel = std::sqrt(num / den);
            const double us =
                q4bench::kernel_us([&](cudaStream_t st) { q4::op_attention(dQ, dK, dV, dpos, maxc, T, dP, dO, st); });
            const double gbs = (double)(pos + T) * AKV * AD * 2 * 4 / (us * 1e3);
            const bool ok = bad == 0 && rel <= 1e-5;
            failures += !ok;
            std::printf("%5d %3d %10.2e %9.1f %8.1f%s\n", pos + T, T, rel, us, gbs, ok ? "" : "  FAIL");
        }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
