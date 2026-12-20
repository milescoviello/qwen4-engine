// m5bench - the Mistral 5 kernels' speed on this card: decode matvecs (GB/s, % of 862), prompt matmuls (TFLOPS) and
// mixers, on checkpoint-sized random weights (four copies of each matrix, taken in turn, so that L2 holds none of
// them).
#include <sys/mman.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include "m5/c12.cuh"
#include "m5/cpuexp.hpp"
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

// a pool of expert slots too big for L2, each a copy of one random expert (scales near 2^-6, its down projection
// grouped as the store holds it), and random latents: about half the hidden values nonzero
static uint8_t* expert_pool(int slots, float* lat, int n, bool host) {
    std::vector<uint8_t> e(SLOT);
    uint32_t r = 12345;
    auto next = [&] { return r = r * 1664525u + 1013904223u; };
    for (auto& b : e) b = uint8_t(next() >> 24);
    for (uint64_t i = W1B; i < W1B + S1B; ++i) e[i] = uint8_t(119 + (next() >> 30));
    for (uint64_t i = W1B + S1B + W2B; i < SLOT; ++i) e[i] = uint8_t(119 + (next() >> 30));
    group_down_host(e.data() + DOWN);
    uint8_t* pool;
    if (host)
        cudaMallocHost(&pool, size_t(slots) * SLOT);
    else
        cudaMalloc(&pool, size_t(slots) * SLOT);
    for (int s = 0; s < slots; ++s) cudaMemcpy(pool + size_t(s) * SLOT, e.data(), SLOT, cudaMemcpyDefault);
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = std::sin(0.37f * float(i)) + 0.3f * std::sin(1.9f * float(i));
    cudaMemcpy(lat, x.data(), size_t(n) * 4, cudaMemcpyHostToDevice);
    return pool;
}

static double nonzero(const float* h, int n) {
    std::vector<float> v(n);
    cudaMemcpy(v.data(), h, size_t(n) * 4, cudaMemcpyDeviceToHost);
    int nz = 0;
    for (float x : v) nz += x != 0.f;
    return double(nz) / n;
}

// routed experts for a step of T tokens (T * 10 pairs) whose tokens share `shared` of their 10 experts, slots from a
// pool too big for L2 (host: pinned RAM the kernels read over the bus), the slot tables uploaded beforehand: kernel
// time, and GB/s of the distinct experts' bytes read (up whole, down only the nonzero hidden columns); in pinned RAM
// also one token's first 1-6 pairs alone, as a decoding step's few misses would be
static void bench_experts(bool host) {
    const int slots = 256, TABLES = 64, MAXT = 4;
    const uint8_t** dp;
    cudaMalloc(&dp, size_t(TABLES) * MAXT * K * sizeof(void*));
    float *lat, *h, *yy;
    cudaMalloc(&lat, MAXT * K * RX * 4);
    cudaMalloc(&h, MAXT * K * FE * 4);
    cudaMalloc(&yy, MAXT * K * LAT * 4);
    uint8_t* pool = expert_pool(slots, lat, MAXT * K * RX, host);
    std::vector<std::array<int, 3>> runs = {{1, 0, 10}, {2, 0, 20}, {2, 3, 20}, {2, 5, 20}, {2, 10, 20}, {4, 5, 40}};
    if (host)
        for (int n : {1, 2, 3, 4, 6}) runs.push_back({1, 0, n});
    for (const auto& run : runs) {
        const int T = run[0], shared = run[1], pairs = run[2];
        std::vector<const uint8_t*> tab(size_t(TABLES) * MAXT * K);
        int next = 0, distinct = 0;
        for (int i = 0; i < TABLES; ++i) {
            const uint8_t** row = tab.data() + size_t(i) * MAXT * K;
            for (int k = 0; k < K; ++k) row[k] = pool + size_t(next++ % slots) * SLOT;
            for (int t = 1; t < T; ++t)
                for (int k = 0; k < K; ++k) row[t * K + k] = k < shared ? row[k] : pool + size_t(next++ % slots) * SLOT;
            for (int p = pairs; p < T * K; ++p) row[p] = nullptr;
            if (i == 0) distinct = std::min(pairs, K + (T - 1) * (K - shared));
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
        const double nz = nonzero(h, pairs * FE), bytes = distinct * (double(DOWN) + nz * double(DOWNB));
        if (host && pairs < K) {
            int* flags = nullptr;  // the step's miss count, then the pairs' CPU rows
            const int one = 1;
            cudaMalloc(&flags, (1 + MAXT * K) * sizeof(int));
            RamList* list = nullptr;
            cudaMalloc(&list, sizeof(RamList));
            cudaMemcpy(flags, &one, sizeof(int), cudaMemcpyHostToDevice);
            int i2 = 0;
            const double ram = timed(
                [&] {
                    experts_ram(dp + size_t(i2++ % TABLES) * MAXT * K, flags, lat + NE, RX, h, yy, flags + 1, list,
                                T * K, nullptr);
                },
                200);
            cudaFree(flags), cudaFree(list);
            std::printf("routed experts in pinned RAM, %d pairs, the down pass split: %7.1f us  %6.1f GB/s\n", pairs,
                        ram * 1e6, bytes / ram / 1e9);
        }
        std::printf(
            "routed experts%s, T=%d sharing %2d of 10, %2d pairs: %7.1f us  %6.1f GB/s  %5.1f%% of 862 (%d distinct, "
            "%.0f%% of hidden values nonzero)\n",
            host ? " in pinned RAM" : "", T, shared, pairs, sec * 1e6, bytes / sec / 1e9, 100 * bytes / sec / 1e9 / 862,
            distinct, 100 * nz);
    }
    if (host)
        cudaFreeHost(pool);
    else
        cudaFree(pool);
    cudaFree(dp), cudaFree(lat), cudaFree(h), cudaFree(yy);
}

// routed experts on the CPU as a decoding step runs them: J jobs of n tokens each, experts from a pool too big for the
// last-level cache, the engine's thread count; time a run and GB/s of the experts read
static void bench_cpu_experts(int threads) {
    const int POOL = 96;
    const size_t bytes = (size_t(POOL) * SLOT + (2u << 20) - 1) / (2u << 20) * (2u << 20);
    uint8_t* pool = static_cast<uint8_t*>(std::aligned_alloc(2u << 20, bytes));
    madvise(pool, bytes, MADV_HUGEPAGE);  // as the store holds its RAM tier
    for (size_t i = 0; i < size_t(POOL) * SLOT; ++i) pool[i] = uint8_t(i * 2654435761u >> 13);
    for (int e = 0; e < POOL; ++e) {  // scales in a sane range
        uint8_t* b = pool + size_t(e) * SLOT;
        std::memset(b + W1B, 120, S1B);
        std::memset(b + W1B + S1B + W2B, 120, S2B);
    }
    std::vector<float> lat(4 * LAT), y(16 * 4 * LAT);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = float(std::sin(0.1 * i));
    CpuExperts cpu(threads);
    for (auto [j_, n_] : {std::pair{1, 1}, {2, 1}, {3, 1}, {4, 1}, {3, 2}}) {
        const int J = j_, n = n_;
        int next = 0;
        auto jobs = [&] {
            std::vector<CpuJob> v;
            for (int j = 0; j < J; ++j) {
                const uint8_t* r = pool + size_t(next++ % POOL) * SLOT;
                CpuJob c{{r, r + W1B, r + DOWN}, n, {}, {}};
                for (int t = 0; t < n; ++t) c.lat[t] = lat.data() + t * LAT, c.y[t] = y.data() + (j * 4 + t) * LAT;
                v.push_back(c);
            }
            return v;
        };
        for (int w = 0; w < 20; ++w) cpu.run(jobs());
        const int reps = 400;
        double t0 = now();
        for (int r = 0; r < reps; ++r) cpu.run(jobs());
        double sec = (now() - t0) / reps;
        std::printf("cpu experts, %d jobs of %d token%s, %d threads: %7.1f us  %6.1f GB/s\n", J, n, n > 1 ? "s" : "",
                    threads, sec * 1e6, J * double(SLOT) / sec / 1e9);
    }
}

// the int8 prompt matmul at the GDP projection's shape: the pipelined kernel and the one-stage one
static void bench_gemm8() {
    const int R = GPROJ, C = E;
    int8_t *w8, *x8;
    float *wf, *xf, *yy;
    cudaMalloc(&w8, size_t(R) * C), cudaMalloc(&wf, size_t(R) * C / 32 * 4);
    cudaMalloc(&x8, size_t(4096) * C), cudaMalloc(&xf, size_t(4096) * C / 32 * 4);
    cudaMalloc(&yy, size_t(4096) * R * 4);
    cudaMemset(w8, 3, size_t(R) * C), cudaMemset(x8, 5, size_t(4096) * C);
    cudaMemset(wf, 0, size_t(R) * C / 32 * 4), cudaMemset(xf, 0, size_t(4096) * C / 32 * 4);
    const GemmW g{WFmt::Q8, R, C, w8, nullptr, wf, 1};
    for (int t : {1024, 4096}) {
        const double ops = 2.0 * R * C * t;
        const double a = timed([&] { gemm8(g, x8, xf, t, yy, R, nullptr); }, 10);
        const double b = timed([&] { gemm8_simple(g, x8, xf, t, yy, R, nullptr); }, 10);
        std::printf("matmul q8 int8 %d x %d, T=%d: pipelined %7.1f us %6.1f TOPS, one-stage %7.1f us %6.1f TOPS\n", R,
                    C, t, a * 1e6, ops / a / 1e12, b * 1e6, ops / b / 1e12);
    }
    cudaFree(w8), cudaFree(wf), cudaFree(x8), cudaFree(xf), cudaFree(yy);
}

static float* randf(size_t n, float scale, uint32_t seed) {
    std::vector<float> h(n);
    for (auto& x : h) seed = seed * 1664525u + 1013904223u, x = scale * (float(seed >> 8) / 16777216.f - 0.5f);
    float* d;
    cudaMalloc(&d, n * 4);
    cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
    return d;
}

// a prompt's mixers: the GDP recurrence (decoding sizes: GB/s of the state read and written) and the sparse attention
// over 2048 selected keys a token (TFLOPS of its two-plane MMAs)
static void bench_mixers() {
    for (int T : {2, 512}) {
        float *conv = randf(size_t(T) * GCONV, 2.f, 1), *proj = randf(size_t(T) * GPROJ, 2.f, 2),
              *al = randf(GH, 1.f, 3), *dt = randf(GH, 1.f, 4), *S = randf(size_t(GH) * GK * GV, 0.02f, 5),
              *o = randf(size_t(T) * GO, 0.f, 6), *sc = randf(size_t(T) * GH * GSC, 0.f, 7);
        const double sec =
            timed([&] { gdp_step(conv, proj, al, dt, S, o, sc, T, nullptr, nullptr); }, T > 8 ? 20 : 500);
        const double gbs = 2.0 * GH * GK * GV * 4 / sec / 1e9;
        std::printf("gdp recurrence, T=%d: %7.1f us  %5.2f us a token  %6.1f GB/s of state  %5.1f%% of 862\n", T,
                    sec * 1e6, sec * 1e6 / T, gbs, 100 * gbs / 862);
        for (float* p : {conv, proj, al, dt, S, o, sc}) cudaFree(p);
    }
    const int cap = 65536, T = 512;
    std::vector<uint8_t> kv(size_t(cap) * AD);
    uint32_t r = 9;
    for (auto& x : kv) r = r * 1664525u + 1013904223u, x = uint8_t((r >> 8) % 127) | uint8_t((r >> 20) & 0x80);
    uint8_t *k, *v;
    cudaMalloc(&k, kv.size()), cudaMalloc(&v, kv.size());
    cudaMemcpy(k, kv.data(), kv.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(v, kv.data(), kv.size(), cudaMemcpyHostToDevice);
    std::vector<float> scales(size_t(cap) * 2, 1.f / 64);
    float *ks = randf(scales.size(), 0.f, 1), *vs = randf(scales.size(), 0.f, 2);
    cudaMemcpy(ks, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vs, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    const AttnCache c{k, v, nullptr, ks, vs, nullptr, cap};
    float *ax = randf(size_t(T) * AXR, 2.f, 3), *o = randf(size_t(T) * AQ, 0.f, 4),
          *part = randf(ATTN_PART_FLOATS, 0.f, 5);
    int *sel, *posp;
    cudaMalloc(&sel, size_t(T) * TOPK * 4), cudaMalloc(&posp, 4);
    for (int pos : {1500, 60000}) {
        std::vector<int> h(size_t(T) * TOPK);
        for (auto& j : h) r = r * 1664525u + 1013904223u, j = int((r >> 4) % uint32_t(pos));
        cudaMemcpy(sel, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(posp, &pos, 4, cudaMemcpyHostToDevice);
        const double sec = timed([&] { attn(ax, c, sel, posp, T, o, part, nullptr); }, 10);
        const double flops = 2.0 * 2 * 2 * T * AH * std::min(pos, TOPK) * double(AD);
        std::printf("sparse attention, T=%d at %d: %7.1f us  %6.1f TFLOPS (two planes: 2 MMAs per product)\n", T, pos,
                    sec * 1e6, flops / sec / 1e12);
    }
    for (void* p :
         {(void*)k, (void*)v, (void*)ks, (void*)vs, (void*)ax, (void*)o, (void*)part, (void*)sel, (void*)posp})
        cudaFree(p);
}

// decoding's key selection at depth: index scores over every earlier position (FP8 index keys, read once a query)
// and the top 2,048 of them, for a round of 1 and 2 queries (GB/s of the index keys read)
// a draft's head (the output head in 4 bits) whole and over a vocabulary of 16,384 + 4,096 rows: its matvec and the
// most likely token
static void bench_draft_head() {
    Mat m;
    m.fmt = Fmt::Q4, m.rows = V, m.cols = E;
    void* w = nullptr;
    cudaMalloc(&w, size_t(V) * E / 2);
    cudaMemset(w, 0x5a, size_t(V) * E / 2);
    m.w = w;
    float* sc = randf(size_t(V) * E / 32, 0.01f, 5);
    m.f = sc;
    float *x = randf(E, 1.f, 6), *y, *p;
    int *out, n = 20480;
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = int((uint64_t(i) * 2654435761u) % V);
    int *di, *dn;
    cudaMalloc(&di, size_t(n) * 4), cudaMalloc(&dn, 4), cudaMalloc(&y, size_t(V) * 4), cudaMalloc(&out, 4);
    cudaMalloc(&p, 4);
    cudaMemcpy(di, ids.data(), size_t(n) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dn, &n, 4, cudaMemcpyHostToDevice);
    const double whole = timed([&] { mv(m, x, E, y, V, 1, nullptr), top_prob(y, V, out, p, nullptr); }, 200);
    const double listed =
        timed([&] { mv_rows(m, di, dn, 65536, x, y, nullptr), top_prob_listed(y, dn, di, out, p, nullptr); }, 200);
    std::printf("draft head, 262,144 rows: %7.1f us; %d listed rows: %7.1f us (%.1f GB/s)\n", whole * 1e6, n,
                listed * 1e6, double(n) * E / 2 / listed / 1e9);
    cudaFree(w), cudaFree(sc), cudaFree(x), cudaFree(y), cudaFree(p), cudaFree(out), cudaFree(di), cudaFree(dn);
}

// a verification's rows of logits to their top 32 for the host's sampler (GB/s of the logits read)
static void bench_top_n() {
    for (int rows : {2, 3, 4}) {
        float *x = randf(size_t(rows) * V, 4.f, 7), *cv, *tv;
        int *ci, *ti;
        cudaMalloc(&cv, size_t(rows) * TOP_N_CAND * 4), cudaMalloc(&ci, size_t(rows) * TOP_N_CAND * 4);
        cudaMalloc(&tv, size_t(rows) * TOP_N * 4), cudaMalloc(&ti, size_t(rows) * TOP_N * 4);
        const double sec = timed([&] { top_n(x, rows, cv, ci, tv, ti, nullptr); }, 200);
        std::printf("top 32 of %d rows of logits: %7.1f us  %6.1f GB/s\n", rows, sec * 1e6,
                    double(rows) * V * 4 / sec / 1e9);
        cudaFree(x), cudaFree(cv), cudaFree(ci), cudaFree(tv), cudaFree(ti);
    }
}

static void bench_select() {
    const int cap = 524288 + 8;
    uint8_t* ik;
    cudaMalloc(&ik, size_t(cap) * ID);
    cudaMemset(ik, 0x38, size_t(cap) * ID);
    float* iks = randf(cap, 1.f, 3);
    const AttnCache c{nullptr, nullptr, ik, nullptr, nullptr, iks, cap};
    float *qi = randf(4 * IH * ID, 1.f, 4), *wi = randf(4 * IH, 1.f, 5), *scores;
    int *sel, *posp, *work;
    cudaMalloc(&scores, size_t(4) * cap * 4), cudaMalloc(&sel, size_t(4) * TOPK * 4), cudaMalloc(&posp, 4);
    cudaMalloc(&work, TOPK_WORK_INTS * 4);
    cudaMemset(work, 0, TOPK_WORK_INTS * 4);
    for (int pos : {65536, 262144, 524288})
        for (int T : {1, 2}) {
            cudaMemcpy(posp, &pos, 4, cudaMemcpyHostToDevice);
            const double a = timed([&] { index_scores(qi, wi, c, posp, pos, T, scores, cap, nullptr); }, 50);
            const double b = timed([&] { topk(scores, cap, posp, T, sel, work, nullptr); }, 50);
            const double gbs = double(T) * pos * ID / a / 1e9;
            std::printf(
                "key selection at %d, T=%d: index scores %7.1f us (%6.1f GB/s, %5.1f%% of 862), top-k %7.1f us\n", pos,
                T, a * 1e6, gbs, 100 * gbs / 862, b * 1e6);
        }
    for (void* p : {(void*)ik, (void*)iks, (void*)qi, (void*)wi, (void*)scores, (void*)sel, (void*)posp, (void*)work})
        cudaFree(p);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "gemm8") {
        bench_gemm8();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "select") {
        bench_select();
        bench_top_n();
        bench_draft_head();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "mixers") {
        bench_mixers();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "experts") {
        bench_experts(argc > 2 && std::string(argv[2]) == "host");
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "cpu") {
        bench_cpu_experts(argc > 2 ? std::atoi(argv[2]) : 12);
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
        for (int t : {1, 2, 3, 4}) {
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
        const uint8_t** dp;
        cudaMalloc(&dp, K * sizeof(void*));
        float *lat, *h, *yy;
        cudaMalloc(&lat, K * RX * 4);
        cudaMalloc(&h, K * FE * 4);
        cudaMalloc(&yy, K * LAT * 4);
        uint8_t* pool = expert_pool(slots, lat, K * RX, false);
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
        const double nz = nonzero(h, K * FE);
        std::printf(
            "routed experts, 10 for one token: %7.1f us  %6.1f GB/s (with a 80-byte upload of slots; %.0f%% of "
            "hidden values nonzero)\n",
            sec * 1e6, K * (double(DOWN) + nz * double(DOWNB)) / sec / 1e9, 100 * nz);
    }
    bench_gemm8();
    bench_experts(false);
    bench_mixers();
    bench_select();
    return 0;
}
