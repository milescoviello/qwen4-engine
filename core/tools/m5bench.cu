// m5bench - the Mistral 5 kernels' speed on this card: decode matvecs (GB/s, % of 862) and prompt matmuls (TFLOPS),
// on checkpoint-sized random weights (four copies of each matrix, taken in turn, so that L2 holds none of them).
#include <chrono>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

#include "m5/c12.cuh"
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

// routed experts for a step of T tokens (T * 10 pairs) whose tokens share `shared` of their 10 experts, slots from a
// pool too big for L2, the slot tables uploaded beforehand: kernel time, and GB/s of the distinct experts read
static void bench_experts() {
    const int slots = 256, TABLES = 64, MAXT = 4;
    uint8_t* pool;
    cudaMalloc(&pool, size_t(slots) * SLOT);
    cudaMemset(pool, 0x11, size_t(slots) * SLOT);
    const uint8_t** dp;
    cudaMalloc(&dp, size_t(TABLES) * MAXT * K * sizeof(void*));
    float *lat, *h, *yy;
    cudaMalloc(&lat, MAXT * K * RX * 4);
    cudaMalloc(&h, MAXT * K * FE * 4);
    cudaMalloc(&yy, MAXT * K * LAT * 4);
    cudaMemset(lat, 0, MAXT * K * RX * 4);
    for (auto [t_, sh_] : {std::pair{1, 0}, {2, 0}, {2, 3}, {2, 5}, {2, 10}, {4, 5}}) {
        const int T = t_, shared = sh_;
        std::vector<const uint8_t*> tab(size_t(TABLES) * MAXT * K);
        int next = 0, distinct = 0;
        for (int i = 0; i < TABLES; ++i) {
            const uint8_t** row = tab.data() + size_t(i) * MAXT * K;
            for (int k = 0; k < K; ++k) row[k] = pool + size_t(next++ % slots) * SLOT;
            for (int t = 1; t < T; ++t)
                for (int k = 0; k < K; ++k) row[t * K + k] = k < shared ? row[k] : pool + size_t(next++ % slots) * SLOT;
            if (i == 0) distinct = K + (T - 1) * (K - shared);
        }
        cudaMemcpy(dp, tab.data(), tab.size() * sizeof(void*), cudaMemcpyHostToDevice);
        int it = 0;
        double sec = timed(
            [&] {
                const uint8_t* const* d = dp + size_t(it++ % TABLES) * MAXT * K;
                expert_up(d, lat + NE, RX, h, T * K, nullptr);
                expert_down(d, h, yy, T * K, nullptr);
            },
            200);
        std::printf("routed experts, T=%d sharing %2d of 10: %7.1f us  %6.1f GB/s  %5.1f%% of 862 (%d distinct)\n", T,
                    shared, sec * 1e6, distinct * double(SLOT) / sec / 1e9,
                    100 * distinct * double(SLOT) / sec / 1e9 / 862, distinct);
    }
    cudaFree(pool), cudaFree(dp), cudaFree(lat), cudaFree(h), cudaFree(yy);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "experts") {
        bench_experts();
        return 0;
    }
    const int R = GPROJ, C = E, T = 2048, COPIES = 4;
    void *w[COPIES], *x, *y, *xs;
    int8_t* s[COPIES];
    float* f[COPIES];
    for (int i = 0; i < COPIES; ++i) {
        cudaMalloc(&w[i], size_t(R) * C * 2);
        cudaMalloc(&s[i], size_t(R) * C / 32);
        cudaMalloc(&f[i], size_t(R) * C / 32 * 4);
        cudaMemset(w[i], 0x11, size_t(R) * C * 2);
        cudaMemset(s[i], 0, size_t(R) * C / 32);
        cudaMemset(f[i], 0, size_t(R) * C / 32 * 4);
    }
    cudaMalloc(&x, size_t(T) * C * 4);
    cudaMalloc(&xs, size_t(T) * C * 4);
    cudaMalloc(&y, size_t(T) * R * 4);
    cudaMemset(x, 0, size_t(T) * C * 4);
    cudaMemset(xs, 0, size_t(T) * C * 4);
    for (auto [fmt, name, bytes] : {std::tuple<Fmt, const char*, double>{Fmt::BF16, "bf16", 2.0},
                                    {Fmt::C12, "c12", 1.5625},
                                    {Fmt::FP8, "fp8", 1.03125},
                                    {Fmt::Q8, "int8", 1.125}}) {
        const Fmt mf = fmt;
        for (int t : {1, 4}) {
            int it = 0;
            double sec = timed(
                [&] {
                    Mat m;
                    const int i = it++ % COPIES;
                    m.fmt = mf, m.rows = R, m.cols = C, m.w = w[i], m.s = s[i], m.f = f[i];
                    mv(m, static_cast<float*>(x), C, static_cast<float*>(y), R, t, nullptr);
                },
                48);
            double gbs = R * double(C) * bytes / sec / 1e9;
            std::printf("matvec %-4s %5d x %d, T=%d: %7.1f us  %6.1f GB/s  %5.1f%% of 862\n", name, R, C, t, sec * 1e6,
                        gbs, 100 * gbs / 862);
        }
    }
    for (auto [fmt, name] : {std::pair<WFmt, const char*>{WFmt::BF16, "bf16"},
                             {WFmt::C12, "c12"},
                             {WFmt::FP8, "fp8"},
                             {WFmt::Q8, "int8"}}) {
        GemmW g{fmt, R, C, w[0], s[0], f[0]};
        double sec = timed([&] { gemm(g, static_cast<uint16_t*>(xs), C, T, static_cast<float*>(y), R, nullptr); }, 5);
        std::printf("matmul %-4s %5d x %d, T=%d: %7.2f ms  %6.1f TFLOPS (split activations: 2 MMAs per product)\n",
                    name, R, C, T, sec * 1e3, 2.0 * R * C * T * 2 / sec / 1e12);
    }
    // a 12.5-bit matrix widened to BF16 (a prompt's matmul past C12_WIDEN_T tokens), against its matmul at that size
    {
        int it = 0;
        double sec = timed(
            [&] {
                const int i = it++ % COPIES;
                c12_to_bf16(static_cast<const uint8_t*>(w[i]), static_cast<uint16_t*>(w[(i + 1) % COPIES]), R, C,
                            nullptr);
            },
            20);
        std::printf("c12 to bf16 %5d x %d: %7.1f us  %6.1f GB/s  %5.1f%% of 862\n", R, C, sec * 1e6,
                    R * double(C) * 3.5625 / sec / 1e9, 100 * R * double(C) * 3.5625 / sec / 1e9 / 862);
        for (int t : {256, 1024})
            for (auto [fmt, name] : {std::pair<WFmt, const char*>{WFmt::BF16, "bf16"}, {WFmt::C12, "c12"}}) {
                GemmW g{fmt, R, C, w[0], nullptr};
                double ms =
                    timed([&] { gemm(g, static_cast<uint16_t*>(xs), C, t, static_cast<float*>(y), R, nullptr); }, 10);
                std::printf("matmul %-4s %5d x %d, T=%d: %7.1f us\n", name, R, C, t, ms * 1e6);
            }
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
    bench_experts();
    return 0;
}
