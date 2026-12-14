// q4attn: QSA block selection and the attention over the selected blocks, on synthetic queries and caches.
// The NVFP4 writer against the host's quantizer, also through a ring with a host copy; the pooled keys over a run of
// windows against the host's; the scores (E4M3 keys and queries) against a double-precision reference; each token's
// picks against the exact top 512 of those scores (ties to the lower pool); the union, and the scratch left zero; the
// attention over the union against a double-precision reference with the visibility rule worked out on the host, and
// bit for bit the same over a VRAM ring with a mapped host copy, and with two sessions in one step. The per-row
// attention (op_attention_tok) against the same reference, the same over the ring, and each row bit for bit the same as
// that row alone in a window of one. Cases cover short windows (every pool picked), ties at the boundary, zero scores,
// and caches to 262k cells; then the speed of each at contexts to 1M cells.
//   q4attn
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
// a random NVFP4 cache: code bytes from the hash, scales E4M3 0x28 .. 0x3f (0.125 to 1.875)
__host__ __device__ uint8_t nvbyte(uint64_t seed, int64_t i) {
    const uint32_t r = (uint32_t)((hval(seed + (uint64_t)i) + 1.0f) * 8388608.0f);
    return i % q4::qsa::KVROW < AD / 2 ? (uint8_t)r : (uint8_t)(0x28 + r % 24);
}
__global__ void k_fill(uint8_t* x, int64_t n, uint64_t seed) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        x[i] = nvbyte(seed, i);
}
constexpr uint64_t KSEED = 1ull << 40, VSEED = 2ull << 40;
float e2m1f(uint32_t c) {
    const uint32_t l = c & 7u;
    const float m = l < 4u ? 0.5f * l : l < 6u ? (float)l - 2.0f : 2.0f * l - 8.0f;
    return c & 8u ? -m : m;
}
uint8_t f2e(float x) {
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
float e2f(uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

// session 0's window of T rows from pos as a step's rows (one device buffer, rewritten each call)
q4::StepRows* rows_for(int pos, int T) {
    static q4::StepRows* d = [] {
        q4::StepRows* p;
        CK(cudaMalloc(&p, sizeof(q4::StepRows)));
        return p;
    }();
    q4::StepRows R{};
    for (int r = 0; r < T; ++r) R.rpos[r] = pos + r;
    R.T[0] = T, R.pos[0] = pos;
    CK(cudaMemcpy(d, &R, sizeof R, cudaMemcpyHostToDevice));
    return d;
}

// The NVFP4 writer against the host's FlashInfer quantizer, bit for bit, on random rows and edge cases: zeros, a
// negative zero, values below the smallest scale, values past the largest (saturating), exact rounding ties.
int kv_test(bool perturb) {
    constexpr int T = 16, KR = q4::qsa::KVROW;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)T * AKV * AD);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * std::exp2((float)(i / 16 % 24) - 12.0f);
    for (int j = 0; j < 16; ++j) {
        x[j] = 0.0f;                                   // group 0: zeros
        x[16 + j] = j == 3 ? -0.0f : 0.0f;             // group 1: a negative zero
        x[32 + j] = 1e-12f * (j + 1);                  // group 2: under the smallest scale
        x[48 + j] = 5000.0f * (j % 2 ? 1.0f : -1.0f);  // group 3: past the largest
        x[64 + j] = j == 0 ? 6.0f : 0.25f * j;         // group 4: amax 6, scale 1, ties at 0.25, 0.75, ...
    }
    float* d_x;
    uint8_t *d_c, *d_c2;  // K gets the first T / 2 rows, V the rest
    const int pos = 3;
    CK(cudaMalloc(&d_x, x.size() * 4));
    CK(cudaMalloc(&d_c, (size_t)(pos + T) * AKV * KR));
    CK(cudaMalloc(&d_c2, (size_t)(pos + T) * AKV * KR));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    q4::QsaSessions qa;
    qa.kv[0].k = d_c, qa.kv[0].v = d_c2, qa.kv[0].ring = pos + T;
    q4::op_store_kv(d_x, d_x + (size_t)T * AKV * AD / 2, qa, rows_for(pos, T / 2), T / 2, nullptr);
    // the same rows through a ring of T / 2 cells (no slot written twice) with a mapped host copy
    q4::KvCache kr;
    uint8_t *h_k, *h_v;
    CK(cudaMalloc(&kr.k, (size_t)T / 2 * AKV * KR));
    CK(cudaMalloc(&kr.v, (size_t)T / 2 * AKV * KR));
    CK(cudaHostAlloc(&h_k, (size_t)(pos + T) * AKV * KR, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_v, (size_t)(pos + T) * AKV * KR, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&kr.hk), h_k, 0));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&kr.hv), h_v, 0));
    kr.ring = T / 2;
    qa.kv[0] = kr;
    q4::op_store_kv(d_x, d_x + (size_t)T * AKV * AD / 2, qa, rows_for(pos, T / 2), T / 2, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> got((size_t)T * AKV * KR);
    CK(cudaMemcpy(got.data(), d_c + (size_t)pos * AKV * KR, got.size() / 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data() + got.size() / 2, d_c2 + (size_t)pos * AKV * KR, got.size() / 2, cudaMemcpyDeviceToHost));
    if (perturb) got[200] ^= 0x10;
    long bad = 0;
    {
        const size_t half = got.size() / 2, rb = (size_t)AKV * KR;
        bad += std::memcmp(h_k + pos * rb, got.data(), half) != 0;
        bad += std::memcmp(h_v + pos * rb, got.data() + half, half) != 0;
        std::vector<uint8_t> ring(T / 2 * rb);
        CK(cudaMemcpy(ring.data(), kr.k, ring.size(), cudaMemcpyDeviceToHost));
        for (int c = pos; c < pos + T / 2; ++c)
            bad += std::memcmp(ring.data() + (c % (T / 2)) * rb, got.data() + (c - pos) * rb, rb) != 0;
    }
    for (int r = 0; r < T * AKV; ++r)
        for (int g = 0; g < AD / 16; ++g) {
            float xb[16], amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                xb[j] = __bfloat162float(__float2bfloat16_rn(x[(size_t)r * AD + 16 * g + j]));
                amax = std::max(amax, std::fabs(xb[j]));
            }
            const uint8_t sf = f2e(amax > 0.0f ? amax / 6.0f : 0.0f);
            const float sfr = e2f(sf), os = amax > 0.0f && sfr > 0.0f ? 1.0f / sfr : 0.0f;
            bad += got[(size_t)r * KR + AD / 2 + g] != sf;
            for (int j = 0; j < 16; ++j) {
                const float v = xb[j] * os, a = std::fabs(v);
                const uint32_t c = !(a > 0.25f) ? 0u
                                   : a < 0.75f  ? 1u
                                   : a <= 1.25f ? 2u
                                   : a < 1.75f  ? 3u
                                   : a <= 2.5f  ? 4u
                                   : a < 3.5f   ? 5u
                                   : a <= 5.0f  ? 6u
                                                : 7u;
                const uint32_t want = (std::signbit(v) ? 8u : 0u) | c;
                bad += (got[(size_t)r * KR + 8 * g + j / 2] >> (4 * (j % 2)) & 15u) != want;
            }
        }
    std::printf("nvfp4 writer: %d rows, %ld values or scales off\n", T * AKV, bad);
    for (void* p : {(void*)d_x, (void*)d_c, (void*)d_c2, (void*)kr.k, (void*)kr.v}) cudaFree(p);
    cudaFreeHost(h_k);
    cudaFreeHost(h_v);
    return bad == 0 ? 0 : 1;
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
    CK(cudaMalloc(&d_k, 16ull * ID * 4));
    CK(cudaMalloc(&d_ring, (size_t)q4::qsa::RING * ID * 4));
    CK(cudaMalloc(&d_w, ID * 4));
    CK(cudaMalloc(&d_pooled, (size_t)NPOS / IGROUP * ID));
    q4::QsaSessions qp;
    qp.ring[0] = d_ring, qp.pooled[0] = d_pooled;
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
        q4::op_pool_keys(d_k, d_w, qp, rows_for(pos, T), T, nullptr);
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
    for (void* p : {(void*)d_k, (void*)d_ring, (void*)d_w, (void*)d_pooled}) cudaFree(p);
    return bad == 0 ? 0 : 1;
}

struct Case {
    int pos, T, kind;  // kind 0 random keys, 1 a run of equal keys at the boundary, 2 mostly zero keys
};

}  // namespace

int main() {
    constexpr int MAXC = 1 << 20, KVC = 262144 + 64, NP = MAXC / IGROUP, KR = q4::qsa::KVROW;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> iq(16ull * IH * ID), qg(16ull * AH * 2 * AD), base((size_t)NP * ID);
    for (auto* v : {&iq, &qg})
        for (auto& x : *v) x = ud(rng);
    for (size_t i = 0; i < base.size(); ++i) base[i] = hval(i);
    std::vector<float> iq8(iq.size());
    for (size_t i = 0; i < iq.size(); ++i) iq8[i] = e2f(f2e(iq[i]));
    float *d_iq, *d_qg, *d_O, *d_P;
    uint8_t *d_K, *d_V;
    uint8_t* d_pooled;
    CK(cudaMalloc(&d_iq, iq.size() * 4));
    CK(cudaMalloc(&d_pooled, base.size()));
    CK(cudaMalloc(&d_qg, qg.size() * 4));
    CK(cudaMalloc(&d_K, (size_t)KVC * AKV * KR));
    CK(cudaMalloc(&d_V, (size_t)KVC * AKV * KR));
    CK(cudaMalloc(&d_O, 16ull * AH * AD * 4));
    CK(cudaMalloc(&d_P, q4::attn_part_floats() * 4));
    int* d_L;
    uint8_t* d_S;
    CK(cudaMalloc(&d_L, q4::attn_tok_ints() * 4));
    CK(cudaMalloc(&d_S, q4::attn_tok_stage_bytes()));
    CK(cudaMemcpy(d_iq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qg, qg.data(), qg.size() * 4, cudaMemcpyHostToDevice));
    k_fill<<<1024, 256>>>(d_K, (int64_t)KVC * AKV * KR, KSEED);
    k_fill<<<1024, 256>>>(d_V, (int64_t)KVC * AKV * KR, VSEED);
    q4::QsaScratch s = q4::qsa_alloc(MAXC);
    q4::KvCache kvf;
    kvf.k = d_K, kvf.v = d_V, kvf.ring = KVC;
    // the same cache as a RING-cell ring in VRAM over a mapped host copy of every cell
    constexpr int RING = 4096;
    q4::KvCache kvr;
    uint8_t *h_K, *h_V;
    CK(cudaHostAlloc(&h_K, (size_t)KVC * AKV * KR, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_V, (size_t)KVC * AKV * KR, cudaHostAllocMapped));
    CK(cudaMemcpy(h_K, d_K, (size_t)KVC * AKV * KR, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_V, d_V, (size_t)KVC * AKV * KR, cudaMemcpyDeviceToHost));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&kvr.hk), h_K, 0));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&kvr.hv), h_V, 0));
    CK(cudaMalloc(&kvr.k, (size_t)RING * AKV * KR));
    CK(cudaMalloc(&kvr.v, (size_t)RING * AKV * KR));
    kvr.ring = RING;
    float* d_O2;
    CK(cudaMalloc(&d_O2, 16ull * AH * AD * 4));
    q4::QsaSessions qs;
    qs.sc[0] = s, qs.pooled[0] = d_pooled, qs.kv[0] = kvf;
    q4::QsaSessions qr = qs;
    qr.kv[0] = kvr;
    auto kval = [](uint64_t seed, int c, int kvh, int d) {
        const int64_t row = ((int64_t)c * AKV + kvh) * KR;
        return e2m1f(nvbyte(seed, row + d / 2) >> (4 * (d % 2)) & 15u) * e2f(nvbyte(seed, row + AD / 2 + d / 16));
    };

    int failures = kv_test(perturb) + pool_test(perturb);
    std::printf("%7s %3s %4s %9s %6s %6s %10s %10s %5s %5s\n", "cells", "T", "kind", "score err", "picks", "union",
                "attn err", "tok err", "ring", "alone");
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
        const q4::StepRows* d_rows = rows_for(pos, T);
        q4::op_qsa_select(d_iq, qs, d_rows, T, 1, nullptr);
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
        double num = 0, den = 0, numt = 0;
        long bad = 0;
        bool ring_same = true, alone = true;
        if (pos + T <= KVC) {
            CK(cudaMemcpy(s.u.pools, wp.data(), wp.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(s.u.masks, wm.data(), wm.size() * 4, cudaMemcpyHostToDevice));
            const int wn = (int)wp.size();
            CK(cudaMemcpy(s.u.count, &wn, 4, cudaMemcpyHostToDevice));
            q4::op_attention(d_qg, qs, d_rows, T, 1, d_P, d_O, nullptr);
            std::vector<float> O(16ull * AH * AD), O2(O.size());
            CK(cudaMemcpy(O.data(), d_O, O.size() * 4, cudaMemcpyDeviceToHost));
            // the ring holds the newest RING - MAXQT cells (others garbage), the rest come from the host copy
            CK(cudaMemset(kvr.k, 0xff, (size_t)RING * AKV * KR));
            CK(cudaMemset(kvr.v, 0xff, (size_t)RING * AKV * KR));
            for (int cl = std::max(0, pos + T - (RING - MAXQT)); cl < pos + T; ++cl) {
                const size_t rb = (size_t)AKV * KR;
                CK(cudaMemcpy(kvr.k + (cl % RING) * rb, d_K + cl * rb, rb, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(kvr.v + (cl % RING) * rb, d_V + cl * rb, rb, cudaMemcpyDeviceToDevice));
            }
            q4::op_attention(d_qg, qr, d_rows, T, 1, d_P, d_O2, nullptr);
            CK(cudaMemcpy(O2.data(), d_O2, O2.size() * 4, cudaMemcpyDeviceToHost));
            ring_same = std::memcmp(O.data(), O2.data(), (size_t)T * AH * AD * 4) == 0;
            // each row over its own pools: the same from the ring, and the same as the row alone in a window of one
            // (its picks the union's, the token's bit), whatever rows are beside it
            std::vector<float> Ot(O.size()), Ot2(O.size()), O1((size_t)AH * AD);
            q4::op_attention_tok(d_qg, qs, d_rows, T, 1, d_P, d_L, d_S, d_O, nullptr);
            CK(cudaMemcpy(Ot.data(), d_O, Ot.size() * 4, cudaMemcpyDeviceToHost));
            q4::op_attention_tok(d_qg, qr, d_rows, T, 1, d_P, d_L, d_S, d_O2, nullptr);
            CK(cudaMemcpy(Ot2.data(), d_O2, Ot2.size() * 4, cudaMemcpyDeviceToHost));
            ring_same = ring_same && std::memcmp(Ot.data(), Ot2.data(), (size_t)T * AH * AD * 4) == 0;
            for (int t = 0; t < T && !dense; ++t) {
                const int p = pos + t, a1 = (p + 1) / IGROUP;
                std::vector<int32_t> p1;
                std::vector<uint32_t> m1;
                for (int g = 0; g < a1; ++g)
                    if (want_mask[g] >> t & 1u) p1.push_back(g), m1.push_back(1u);
                p1.push_back(a1), m1.push_back(want_mask[a1] >> t & 1u);
                CK(cudaMemcpy(s.u.pools, p1.data(), p1.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(s.u.masks, m1.data(), m1.size() * 4, cudaMemcpyHostToDevice));
                const int n1 = (int)p1.size();
                CK(cudaMemcpy(s.u.count, &n1, 4, cudaMemcpyHostToDevice));
                q4::op_attention_tok(d_qg + (size_t)t * AH * 2 * AD, qs, rows_for(p, 1), 1, 1, d_P, d_L, d_S, d_O2,
                                     nullptr);
                CK(cudaMemcpy(O1.data(), d_O2, O1.size() * 4, cudaMemcpyDeviceToHost));
                alone = alone && std::memcmp(O1.data(), Ot.data() + (size_t)t * AH * AD, O1.size() * 4) == 0;
            }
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
                        float g = O[((size_t)t * AH + h) * AD + d], gt = Ot[((size_t)t * AH + h) * AD + d];
                        if (perturb && t == 0 && h == 0 && d == 5) g += 1.0f, gt += 1.0f;
                        bad += !std::isfinite(g) + !std::isfinite(gt);
                        num += (g - o) * (g - o);
                        numt += (gt - o) * (gt - o);
                        den += o * o;
                    }
                }
            }
        }
        const double rel = den > 0 ? std::sqrt(num / den) : 0.0, relt = den > 0 ? std::sqrt(numt / den) : 0.0;
        const bool ok = picks_ok && serr <= 1e-5 && bad == 0 && rel <= 1e-5 && relt <= 1e-5 && ring_same && alone;
        failures += !ok;
        std::printf("%7d %3d %4d %9.1e %6s %6d %10.2e %10.2e %5s %5s%s\n", pos + T, T, c.kind, serr,
                    picks_ok ? "exact" : "WRONG", nu, rel, relt, ring_same ? "same" : "DIFF", alone ? "same" : "DIFF",
                    ok ? "" : "  FAIL");
    }
    // two sessions in one step against each alone: the unions and the attention rows bit for bit the same
    {
        const int pos2[2] = {20003, 7001}, T2[2] = {5, 7}, r02[2] = {0, 5};
        q4::QsaScratch s1 = q4::qsa_alloc(MAXC);
        uint8_t* d_pooled1;
        CK(cudaMalloc(&d_pooled1, base.size()));
        {
            std::vector<uint8_t> p0(base.size()), p1(base.size());
            for (size_t i = 0; i < base.size(); ++i) p0[i] = f2e(base[i]), p1[i] = f2e(base[base.size() - 1 - i]);
            CK(cudaMemcpy(d_pooled, p0.data(), p0.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pooled1, p1.data(), p1.size(), cudaMemcpyHostToDevice));
        }
        q4::QsaSessions one[2] = {qs, qs}, two = qs;
        one[1].sc[0] = s1, one[1].pooled[0] = d_pooled1;
        two.sc[1] = s1, two.pooled[1] = d_pooled1, two.kv[1] = kvf;
        auto get = [&](const q4::QsaScratch& sc, std::vector<int32_t>& v) {
            int n = 0;
            CK(cudaMemcpy(&n, sc.u.count, 4, cudaMemcpyDeviceToHost));
            v.assign(1 + 2 * (size_t)n, n);
            CK(cudaMemcpy(v.data() + 1, sc.u.pools, n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(v.data() + 1 + n, sc.u.masks, n * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<int32_t> ua[2], ub[2];
        std::vector<float> Oa(16ull * AH * AD), Ob(Oa.size());
        for (int i = 0; i < 2; ++i) {
            const q4::StepRows* d_rows = rows_for(pos2[i], T2[i]);
            q4::op_qsa_select(d_iq + (size_t)r02[i] * IH * ID, one[i], d_rows, T2[i], 1, nullptr);
            get(i ? s1 : s, ua[i]);
            q4::op_attention(d_qg + (size_t)r02[i] * AH * 2 * AD, one[i], d_rows, T2[i], 1, d_P, d_O, nullptr);
            CK(cudaMemcpy(Oa.data() + (size_t)r02[i] * AH * AD, d_O, (size_t)T2[i] * AH * AD * 4,
                          cudaMemcpyDeviceToHost));
        }
        q4::StepRows R{};
        for (int i = 0, r = 0; i < 2; ++i) {
            R.r0[i] = r, R.T[i] = T2[i], R.pos[i] = pos2[i];
            for (int t = 0; t < T2[i]; ++t, ++r) R.rpos[r] = pos2[i] + t, R.rslot[r] = i;
        }
        q4::StepRows* d_r2;
        CK(cudaMalloc(&d_r2, sizeof R));
        CK(cudaMemcpy(d_r2, &R, sizeof R, cudaMemcpyHostToDevice));
        const int T = T2[0] + T2[1];
        q4::op_qsa_select(d_iq, two, d_r2, T, 2, nullptr);
        get(s, ub[0]);
        get(s1, ub[1]);
        q4::op_attention(d_qg, two, d_r2, T, 2, d_P, d_O, nullptr);
        CK(cudaMemcpy(Ob.data(), d_O, (size_t)T * AH * AD * 4, cudaMemcpyDeviceToHost));
        if (perturb) Ob[7] += 1.0f;
        const bool su = ua[0] == ub[0] && ua[1] == ub[1],
                   so = std::memcmp(Oa.data(), Ob.data(), (size_t)T * AH * AD * 4) == 0;
        std::printf("two sessions in one step: unions %s (%d and %d pools), attention %s\n", su ? "same" : "DIFF",
                    ua[0][0], ua[1][0], so ? "same" : "DIFF");
        failures += !(su && so);
        cudaFree(d_r2);
        cudaFree(d_pooled1);
    }
    // speed: the selection (bytes: the pooled keys it scores), then the attention over the union it leaves and the
    // per-row attention (bytes: the union's K and V for both), each as GB/s and % of 862 GB/s
    {
        std::vector<uint8_t> pb(base.size());
        for (size_t i = 0; i < base.size(); ++i) pb[i] = f2e(base[i]);
        CK(cudaMemcpy(d_pooled, pb.data(), pb.size(), cudaMemcpyHostToDevice));
    }
    std::printf("\n%8s %3s %6s %10s %7s %5s %10s %7s %5s %10s %7s %5s %9s %9s\n", "cells", "T", "union", "select us",
                "GB/s", "%", "attn us", "GB/s", "%", "tok us", "GB/s", "%", "ring attn", "ring tok");
    for (int cells : {2048, 4096, 65536, 262144, MAXC})
        for (int T : {1, 8, 16}) {
            const int pos = cells - T;
            const q4::StepRows* d_rows = rows_for(pos, T);
            const double sel_us =
                q4bench::kernel_us([&](cudaStream_t st) { q4::op_qsa_select(d_iq, qs, d_rows, T, 1, st); });
            int nu = cells / IGROUP + 1;
            if (cells / IGROUP > TOP) CK(cudaMemcpy(&nu, s.u.count, 4, cudaMemcpyDeviceToHost));
            double at_us = 0, tok_us = 0, rat_us = 0, rtok_us = 0;
            if (cells <= KVC) {
                at_us = q4bench::kernel_us(
                    [&](cudaStream_t st) { q4::op_attention(d_qg, qs, d_rows, T, 1, d_P, d_O, st); });
                tok_us = q4bench::kernel_us(
                    [&](cudaStream_t st) { q4::op_attention_tok(d_qg, qs, d_rows, T, 1, d_P, d_L, d_S, d_O, st); });
                // the same with the cells past a RING-cell VRAM ring read from mapped host memory
                rat_us = q4bench::kernel_us(
                    [&](cudaStream_t st) { q4::op_attention(d_qg, qr, d_rows, T, 1, d_P, d_O, st); });
                rtok_us = q4bench::kernel_us(
                    [&](cudaStream_t st) { q4::op_attention_tok(d_qg, qr, d_rows, T, 1, d_P, d_L, d_S, d_O, st); });
            }
            const double sel_gbs = cells / IGROUP > TOP ? (double)cells / IGROUP * ID / (sel_us * 1e3) : 0.0;
            const double at_gbs = at_us > 0 ? (double)nu * IGROUP * AKV * KR * 2 / (at_us * 1e3) : 0.0;
            const double tok_gbs = tok_us > 0 ? at_gbs * at_us / tok_us : 0.0;
            std::printf("%8d %3d %6d %10.1f %7.1f %5.1f %10.1f %7.1f %5.1f %10.1f %7.1f %5.1f %9.1f %9.1f\n", cells, T,
                        nu, sel_us, sel_gbs, 100.0 * sel_gbs / 862.0, at_us, at_gbs, 100.0 * at_gbs / 862.0, tok_us,
                        tok_gbs, 100.0 * tok_gbs / 862.0, rat_us, rtok_us);
        }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
