// m5bench - the Mistral 5 kernels' speed on this card: decode matvecs (GB/s, % of 862) and prompt matmuls (TFLOPS),
// on checkpoint-sized random weights.
#include <chrono>
#include <cstdio>
#include <tuple>
#include <vector>

#include "m5/gemm.cuh"
#include "m5/geo.hpp"
#include "m5/kern.cuh"

using namespace m5;
using namespace m5::geo;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
static double timed(F f, int reps) {
    f();
    cudaDeviceSynchronize();
    double t0 = now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return (now() - t0) / reps;
}

int main() {
    const int R = GPROJ, C = E, T = 2048;
    void *w, *x, *y, *xs;
    int8_t* s;
    float* f;
    cudaMalloc(&w, size_t(R) * C * 2);
    cudaMalloc(&s, size_t(R) * C / 32);
    cudaMalloc(&f, size_t(R) * C / 32 * 4);
    cudaMalloc(&x, size_t(T) * C * 4);
    cudaMalloc(&xs, size_t(T) * C * 4);
    cudaMalloc(&y, size_t(T) * R * 4);
    cudaMemset(w, 0x11, size_t(R) * C * 2);
    cudaMemset(s, 0, size_t(R) * C / 32);
    cudaMemset(f, 0, size_t(R) * C / 32 * 4);
    cudaMemset(x, 0, size_t(T) * C * 4);
    cudaMemset(xs, 0, size_t(T) * C * 4);
    for (auto [fmt, name, bytes] : {std::tuple<Fmt, const char*, double>{Fmt::BF16, "bf16", 2.0},
                                    {Fmt::FP8, "fp8", 1.03125},
                                    {Fmt::Q8, "int8", 1.125}}) {
        Mat m;
        m.fmt = fmt, m.rows = R, m.cols = C, m.w = w, m.s = s, m.f = f;
        for (int t : {1, 4}) {
            double sec = timed([&] { mv(m, static_cast<float*>(x), C, static_cast<float*>(y), R, t, nullptr); }, 50);
            double gbs = R * double(C) * bytes / sec / 1e9;
            std::printf("matvec %-4s %5d x %d, T=%d: %7.1f us  %6.1f GB/s  %5.1f%% of 862\n", name, R, C, t, sec * 1e6,
                        gbs, 100 * gbs / 862);
        }
    }
    for (auto [fmt, name] :
         {std::pair<WFmt, const char*>{WFmt::BF16, "bf16"}, {WFmt::FP8, "fp8"}, {WFmt::Q8, "int8"}}) {
        GemmW g{fmt, R, C, w, s, f};
        double sec = timed([&] { gemm(g, static_cast<uint16_t*>(xs), C, T, static_cast<float*>(y), R, nullptr); }, 5);
        std::printf("matmul %-4s %5d x %d, T=%d: %7.2f ms  %6.1f TFLOPS (split activations: 2 MMAs per product)\n",
                    name, R, C, T, sec * 1e3, 2.0 * R * C * T * 2 / sec / 1e12);
    }
    // routed experts for one token: 10 slots of a pool too big for L2
    {
        const int slots = 256;
        uint8_t* pool;
        cudaMalloc(&pool, size_t(slots) * SLOT);
        cudaMemset(pool, 0x11, size_t(slots) * SLOT);
        const uint8_t** dp;
        cudaMalloc(&dp, K * sizeof(void*));
        float *lat, *h, *yy;
        cudaMalloc(&lat, K * RX * 4);
        cudaMalloc(&h, K * FE * 4);
        cudaMalloc(&yy, K * LAT * 4);
        cudaMemset(lat, 0, K * RX * 4);
        int it = 0;
        std::vector<const uint8_t*> ptrs(K);
        double sec = timed(
            [&] {
                for (int k = 0; k < K; ++k) ptrs[k] = pool + size_t((it * K + k) % slots) * SLOT;
                ++it;
                cudaMemcpy(dp, ptrs.data(), K * sizeof(void*), cudaMemcpyHostToDevice);
                expert_up(dp, lat + NE, RX, h, K, nullptr);
                expert_down(dp, h, yy, K, nullptr);
            },
            50);
        std::printf("routed experts, 10 for one token: %7.1f us  %6.1f GB/s (with a 80-byte upload of slots)\n",
                    sec * 1e6, K * double(SLOT) / sec / 1e9);
    }
    return 0;
}
