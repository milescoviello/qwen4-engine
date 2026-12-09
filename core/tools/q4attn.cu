// q4attn: QSA block selection and the attention over the selected blocks, on synthetic queries and caches.
// The pooled keys over a run of windows against the host's; the scores (E4M3 keys and queries) against a
// double-precision reference; each token's picks against the exact top 512 of those scores (ties to the lower pool);
// the union, and the scratch left zero; the attention over the union against a double-precision reference with the
// visibility rule worked out on the host. Cases cover short windows (every pool picked), ties at the boundary, zero
// scores, and caches to 262k cells; then the speed of both at contexts to 1M cells.
//   q4attn
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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
#include "qsa.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

using namespace q4::geo;
using q4::qsa::TOP;

namespace {

__host__ __device__ float hval(uint64_t i) {
    uint64_t z = i + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (float)(z >> 40) * (2.0f / 16777216.0f) - 1.0f;
}
__global__ void k_fill(float* x, int64_t n, uint64_t seed) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        x[i] = hval(seed + (uint64_t)i);
}
constexpr uint64_t KSEED = 1ull << 40, VSEED = 2ull << 40;
uint8_t f2e(float x) {
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
float e2f(uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

// The pooled keys of a run of windows (one cut back, as after a verify) against the host's: E4M3 of the mean of the
// group's last-written rows, RMS-normed, roped at the group start. A byte may differ only where the exact value sits
// within 1e-5 of a rounding midpoint.
int pool_test(bool perturb) {
    constexpr int NPOS = 400;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> w(ID), rows((size_t)NPOS * ID);
    for (auto& x : w) x = 1.0f + 0.25f * ud(rng);
    float *d_k, *d_ring, *d_w;
    uint8_t* d_pooled;
    int* d_pos;
    CK(cudaMalloc(&d_k, 16ull * ID * 4));
    CK(cudaMalloc(&d_ring, (size_t)q4::qsa::RING * ID * 4));
    CK(cudaMalloc(&d_w, ID * 4));
    CK(cudaMalloc(&d_pooled, (size_t)NPOS / IGROUP * ID));
    CK(cudaMalloc(&d_pos, 4));
    CK(cudaMemcpy(d_w, w.data(), ID * 4, cudaMemcpyHostToDevice));
    // (start, T) windows; the one at 101 is cut to 102 by the next
    const int wins[][2] = {{0, 1},   {1, 3},   {4, 16},  {20, 5},   {25, 2},  {27, 9},   {36, 16},  {52, 16}, {68, 7},
                           {75, 16}, {91, 10}, {101, 8}, {102, 16}, {118, 1}, {119, 13}, {132, 16}, {148, 12}};
    int pos = 0;
    for (const auto& wn : wins) {
        pos = wn[0];
        const int T = wn[1];
        std::vector<float> k((size_t)T * ID);
        for (auto& x : k) x = ud(rng);
        std::copy(k.begin(), k.end(), rows.begin() + (size_t)pos * ID);
        CK(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
        q4::op_pool_keys(d_k, d_ring, d_w, d_pos, T, d_pooled, nullptr);
        pos += T;
    }
    const int ng = pos / IGROUP;
    std::vector<uint8_t> got((size_t)ng * ID);
    CK(cudaMemcpy(got.data(), d_pooled, got.size(), cudaMemcpyDeviceToHost));
    if (perturb) got[77] ^= 1;
    long bad = 0;
    for (int g = 0; g < ng; ++g) {
        std::vector<double> m(ID), v(ID);
        double ss = 0;
        for (int j = 0; j < ID; ++j) {
            for (int r = 0; r < IGROUP; ++r) m[j] += rows[(size_t)(IGROUP * g + r) * ID + j];
            m[j] /= IGROUP;
            ss += m[j] * m[j];
        }
        for (int j = 0; j < ID; ++j) v[j] = m[j] / std::sqrt(ss / ID + 1e-6) * w[j];
        for (int j = 0; j < ID; ++j) {
            double r = v[j];
            if (j < NROT) {
                const int i = j % (NROT / 2);
                const double a = (double)(IGROUP * g) * std::pow(1.0e7, -2.0 * i / NROT);
                r = j < NROT / 2 ? v[j] * std::cos(a) - v[j + NROT / 2] * std::sin(a)
                                 : v[j] * std::cos(a) + v[j - NROT / 2] * std::sin(a);
            }
            const uint8_t want = f2e((float)r), b = got[(size_t)g * ID + j];
            if (b == want) continue;
            const double mid = 0.5 * ((double)e2f(b) + e2f(want));
            bad += std::fabs(r - mid) > 1e-5 * std::fabs(r) || std::abs((int)b - (int)want) != 1;
        }
    }
    std::printf("pooled keys: %d groups over %zu windows, %ld bytes off\n", ng, sizeof wins / sizeof wins[0], bad);
    for (void* p : {(void*)d_k, (void*)d_ring, (void*)d_w, (void*)d_pooled, (void*)d_pos}) cudaFree(p);
    return bad == 0 ? 0 : 1;
}

struct Case {
    int pos, T, kind;  // kind 0 random keys, 1 a run of equal keys at the boundary, 2 mostly zero keys
};

}  // namespace

int main() {
    constexpr int MAXC = 1 << 20, KVC = 262144 + 64, NP = MAXC / IGROUP;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> iq(16ull * IH * ID), qg(16ull * AH * 2 * AD), base((size_t)NP * ID);
    for (auto* v : {&iq, &qg})
        for (auto& x : *v) x = ud(rng);
    for (size_t i = 0; i < base.size(); ++i) base[i] = hval(i);
    std::vector<float> iq8(iq.size());
    for (size_t i = 0; i < iq.size(); ++i) iq8[i] = e2f(f2e(iq[i]));
    float *d_iq, *d_qg, *d_K, *d_V, *d_O, *d_P;
    uint8_t* d_pooled;
    int* d_pos;
    CK(cudaMalloc(&d_iq, iq.size() * 4));
    CK(cudaMalloc(&d_pooled, base.size()));
    CK(cudaMalloc(&d_qg, qg.size() * 4));
    CK(cudaMalloc(&d_K, (size_t)KVC * AKV * AD * 4));
    CK(cudaMalloc(&d_V, (size_t)KVC * AKV * AD * 4));
    CK(cudaMalloc(&d_O, 16ull * AH * AD * 4));
    CK(cudaMalloc(&d_P, q4::attn_part_floats() * 4));
    CK(cudaMalloc(&d_pos, 4));
    CK(cudaMemcpy(d_iq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qg, qg.data(), qg.size() * 4, cudaMemcpyHostToDevice));
    k_fill<<<1024, 256>>>(d_K, (int64_t)KVC * AKV * AD, KSEED);
    k_fill<<<1024, 256>>>(d_V, (int64_t)KVC * AKV * AD, VSEED);
    q4::QsaScratch s = q4::qsa_alloc(MAXC);
    auto kval = [](uint64_t seed, int c, int kvh, int d) { return hval(seed + ((uint64_t)c * AKV + kvh) * AD + d); };

    int failures = pool_test(perturb);
    std::printf("%7s %3s %4s %9s %6s %6s %10s\n", "cells", "T", "kind", "score err", "picks", "union", "attn err");
    const Case cases[] = {{0, 1, 0},      {37, 4, 0},     {2040, 16, 0},  {2047, 1, 0},   {2048, 1, 0},
                          {2051, 9, 0},   {5000, 8, 0},   {20000, 1, 1},  {20003, 16, 1}, {30000, 4, 2},
                          {65531, 16, 0}, {262000, 8, 0}, {262143, 1, 0}, {100001, 13, 0}};
    for (const Case& c : cases) {
        const int pos = c.pos, T = c.T, gB = (pos + T) / IGROUP;
        // the case's pooled keys
        std::vector<float> pooled(base.begin(), base.begin() + (size_t)std::max(gB, 1) * ID);
        auto score_ref = [&](int t, int g) {
            double s = 0;
            for (int h = 0; h < IH; ++h) {
                double a = 0;
                for (int d = 0; d < ID; ++d)
                    a += (double)iq8[((size_t)t * IH + h) * ID + d] * pooled[(size_t)g * ID + d];
                s += std::max(a, 0.0);
            }
            return s / std::sqrt((double)ID);
        };
        if (c.kind == 1) {
            // pools [1000, 2500) share a key aimed at token 0's queries, scaled to score at its 300th place
            std::vector<double> sc;
            for (int g = 0; g < gB; ++g)
                if (g < 1000 || g >= 2500) sc.push_back(score_ref(0, g));
            std::nth_element(sc.begin(), sc.begin() + 299, sc.end(), std::greater<double>());
            std::vector<float> u(ID, 0.0f);
            for (int h = 0; h < IH; ++h)
                for (int d = 0; d < ID; ++d) u[d] += iq[(size_t)h * ID + d];
            std::copy(u.begin(), u.end(), pooled.begin() + 1000ull * ID);
            const double a = sc[299] / score_ref(0, 1000);
            for (int g = 1000; g < 2500; ++g)
                for (int d = 0; d < ID; ++d) pooled[(size_t)g * ID + d] = (float)(a * u[d]);
        } else if (c.kind == 2) {
            for (int g = 100; g < gB; ++g)
                if (g % 50 != 0)
                    std::fill(pooled.begin() + (size_t)g * ID, pooled.begin() + (size_t)(g + 1) * ID, 0.0f);
        }
        // stored and scored as E4M3
        std::vector<uint8_t> pb(pooled.size());
        for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = e2f(pb[i] = f2e(pooled[i]));
        CK(cudaMemcpy(d_pooled, pb.data(), pb.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
        q4::op_qsa_select(d_iq, d_pooled, d_pos, T, s, nullptr);
        // while no token sees more than TOP pools the union is implicit
        const bool dense = gB <= TOP;
        int nu = gB + 1;
        if (!dense) CK(cudaMemcpy(&nu, s.u.count, 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> upools(std::max(nu, 1));
        std::vector<uint32_t> umasks(std::max(nu, 1));
        CK(cudaMemcpy(upools.data(), s.u.pools, nu * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(umasks.data(), s.u.masks, nu * 4, cudaMemcpyDeviceToHost));
        // the scores the device ranked, and each token's exact top TOP of them
        double serr = 0;
        bool picks_ok = true;
        std::vector<uint32_t> want_mask(std::max(gB + 1, 1), 0);
        for (int t = 0; t < T; ++t) {
            const int n = (pos + t + 1) / IGROUP;
            std::vector<int> order(n);
            for (int g = 0; g < n; ++g) order[g] = g;
            if (gB > TOP) {
                std::vector<float> sc(n);
                CK(cudaMemcpy(sc.data(), s.score + (size_t)t * s.ld, n * 4, cudaMemcpyDeviceToHost));
                for (int g = 0; g < n; g += std::max(1, n / 4096)) {
                    const double r = score_ref(t, g);
                    serr = std::max(serr, std::fabs(sc[g] - r) / (1.0 + std::fabs(r)));
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            }
            for (int i = 0; i < std::min(n, TOP); ++i) want_mask[order[i]] |= 1u << t;
        }
        // the union expected: picked pools below the window's first partial pool, then the window's own
        const int gA = (pos + 1) / IGROUP;
        std::vector<int32_t> wp;
        std::vector<uint32_t> wm;
        for (int g = 0; g < gA; ++g)
            if (want_mask[g] != 0) wp.push_back(g), wm.push_back(want_mask[g]);
        for (int g = gA; g <= gB; ++g) wp.push_back(g), wm.push_back(want_mask[g]);
        if (perturb && c.pos == 5000) wm[3] ^= 1u;
        if (dense) std::fill(wm.begin(), wm.end(), 0xffffffffu);
        picks_ok = nu == (int)wp.size() && (dense || (std::equal(wp.begin(), wp.end(), upools.begin()) &&
                                                      std::equal(wm.begin(), wm.end(), umasks.begin())));
        // the scratch is left zero
        {
            std::vector<uint32_t> sel(s.ld), any(s.ld / 32 + 1), hist(16ull * q4::qsa::BINS), done(1 + 2 * MAXQT);
            CK(cudaMemcpy(done.data(), s.done, done.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sel.data(), s.sel, sel.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(any.data(), s.any, any.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hist.data(), s.hist, hist.size() * 4, cudaMemcpyDeviceToHost));
            for (auto* v : {&sel, &any, &hist, &done})
                picks_ok = picks_ok && std::all_of(v->begin(), v->end(), [](uint32_t x) { return x == 0; });
        }
        // the attention over the union, against the host's visibility rule
        double num = 0, den = 0;
        long bad = 0;
        if (pos + T <= KVC) {
            CK(cudaMemcpy(s.u.pools, wp.data(), wp.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(s.u.masks, wm.data(), wm.size() * 4, cudaMemcpyHostToDevice));
            const int wn = (int)wp.size();
            CK(cudaMemcpy(s.u.count, &wn, 4, cudaMemcpyHostToDevice));
            q4::op_attention(d_qg, d_K, d_V, d_pos, s.u, T, d_P, d_O, nullptr);
            std::vector<float> O(16ull * AH * AD);
            CK(cudaMemcpy(O.data(), d_O, O.size() * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                const int p = pos + t;
                std::vector<int> cells;
                for (int g = 0; g <= gB; ++g)
                    for (int c4 = 0; c4 < IGROUP; ++c4) {
                        const int cell = IGROUP * g + c4;
                        if (cell <= p && ((want_mask[g] >> t & 1u) || g == (p + 1) / IGROUP)) cells.push_back(cell);
                    }
                for (int h = 0; h < AH; ++h) {
                    const int kvh = h / (AH / AKV);
                    const float* q = &qg[((size_t)t * AH + h) * 2 * AD];
                    std::vector<double> sc(cells.size());
                    double m = -1e300;
                    for (size_t i = 0; i < cells.size(); ++i) {
                        double a = 0;
                        for (int d = 0; d < AD; ++d) a += q[d] * (double)kval(KSEED, cells[i], kvh, d);
                        sc[i] = a / std::sqrt((double)AD);
                        m = std::max(m, sc[i]);
                    }
                    double z = 0;
                    for (auto& x : sc) z += (x = std::exp(x - m));
                    for (int d = 0; d < AD; ++d) {
                        double o = 0;
                        for (size_t i = 0; i < cells.size(); ++i) o += sc[i] * kval(VSEED, cells[i], kvh, d);
                        o = o / z / (1.0 + std::exp(-(double)q[AD + d]));
                        float g = O[((size_t)t * AH + h) * AD + d];
                        if (perturb && t == 0 && h == 0 && d == 5) g += 1.0f;
                        bad += !std::isfinite(g);
                        num += (g - o) * (g - o);
                        den += o * o;
                    }
                }
            }
        }
        const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
        const bool ok = picks_ok && serr <= 1e-5 && bad == 0 && rel <= 1e-5;
        failures += !ok;
        std::printf("%7d %3d %4d %9.1e %6s %6d %10.2e%s\n", pos + T, T, c.kind, serr, picks_ok ? "exact" : "WRONG", nu,
                    rel, ok ? "" : "  FAIL");
    }
    // speed: the selection, then the attention over the union it leaves
    {
        std::vector<uint8_t> pb(base.size());
        for (size_t i = 0; i < base.size(); ++i) pb[i] = f2e(base[i]);
        CK(cudaMemcpy(d_pooled, pb.data(), pb.size(), cudaMemcpyHostToDevice));
    }
    std::printf("\n%8s %3s %6s %11s %11s\n", "cells", "T", "union", "select us", "attn us");
    for (int cells : {2048, 4096, 65536, 262144, MAXC})
        for (int T : {1, 8, 16}) {
            const int pos = cells - T;
            CK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
            const double sel_us =
                q4bench::kernel_us([&](cudaStream_t st) { q4::op_qsa_select(d_iq, d_pooled, d_pos, T, s, st); });
            int nu = cells / IGROUP + 1;
            if (cells / IGROUP > TOP) CK(cudaMemcpy(&nu, s.u.count, 4, cudaMemcpyDeviceToHost));
            double at_us = 0;
            if (cells <= KVC)
                at_us = q4bench::kernel_us(
                    [&](cudaStream_t st) { q4::op_attention(d_qg, d_K, d_V, d_pos, s.u, T, d_P, d_O, st); });
            std::printf("%8d %3d %6d %11.1f %11.1f\n", cells, T, nu, sel_us, at_us);
        }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
