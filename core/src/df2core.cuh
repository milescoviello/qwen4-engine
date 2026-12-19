// df2core.cuh - the DFlash2 block drafter's kernels and its engine-side core for any geometry (hidden size, heads, MLP
// width, block width, sessions, the head's parts): 5 small layers that read hidden rows of the target (its taps) and
// propose the tokens after the newest one in one pass over a block (it, then mask tokens). df2.cu runs Qwen4's,
// mg/draft.cu Muse Glimmer's.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "df2.hpp"
#include "df2pack.hpp"
#include "mmv.cuh"
#include "mq6.cuh"
#include "quant.cuh"

namespace q4::df2 {
namespace {

// what every drafter shares
constexpr int L = 5, HD = 128, WIN = 2048, RANK = 256, TOPK = 16, NTAP = 5, RING = 4096, MAXR = 16, kMaxRings = 4;
constexpr int ACH = 64, AKS = HD + 8;                     // AKS: shared row stride (halves)
constexpr size_t ASMEM = 4 * ACH * AKS * sizeof(__half);  // K and V, hi and lo

// a kernel's geometry from its Geo (N, NH, NKV, FF, B, MAXS, TOPP, EPS, THETA) and what follows from it
#define DF2_GEO(G)                                                                                  \
    [[maybe_unused]] constexpr int N = G::N, NH = G::NH, NKV = G::NKV, FF = G::FF, B = G::B;        \
    [[maybe_unused]] constexpr int NG = N / 16, CS = 4 * NG, QKV = (NH + 2 * NKV) * HD, ND = B - 1; \
    [[maybe_unused]] constexpr int MAXS = G::MAXS, BR = MAXS * B, GH = NH / NKV, TOPP = G::TOPP;    \
    [[maybe_unused]] constexpr int AMAXCH = (WIN - 1 + B + ACH - 1) / ACH;                          \
    [[maybe_unused]] constexpr float EPS = G::EPS;                                                  \
    [[maybe_unused]] constexpr double THETA = G::THETA

// A draft's groups in device memory, 4 ints a group (one session's block of B rows): [0] the session, [1] the anchor,
// [2] the anchor's position
struct Rings {
    const float *k[kMaxRings], *v[kMaxRings];
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("drafter ") + what + ": " + cudaGetErrorString(e));
}
void check(const char* what) {
    ck(cudaGetLastError(), what);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float s[32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) s[w] = v;
    __syncthreads();
    v = lane < (int)(blockDim.x >> 5) ? s[lane] : 0.0f;
    return warp_sum(v);
}
// each block's tokens: its group's anchor, then mask tokens; a row's values over N / 256 blocks, one each a thread, so
// the reads of the table (in host memory, over PCIe) are all in flight at once
template <class Geo>
__global__ void k_embed(const uint8_t* E, int type, uint64_t rb, const int* bm, int mask, float* h) {
    DF2_GEO(Geo);
    const int r = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    const uint8_t* row = E + (uint64_t)(r % B == 0 ? bm[4 * (r / B) + 1] : mask) * rb;
    h[(int64_t)r * N + i] = q4_elem(type, row, i);
}

// y = x rsqrt(mean x^2 + eps) w, a block per row
template <class Geo>
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    DF2_GEO(Geo);
    const float* xr = x + (int64_t)blockIdx.x * N;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / N + EPS);
    for (int i = threadIdx.x; i < N; i += blockDim.x) y[(int64_t)blockIdx.x * N + i] = xr[i] * r * w[i];
}

// The grouped dynamic 2-tap convolution over each block's rows: out[b][c] = resid[b][c] + sum over o in {0, 1} with
// row b - o in the same block of (base[o][c] + dyn[b][o][c / 16]) x[b - o][c]; dyn rows of CS, this convolution's half
// at dyn_off.
template <class Geo>
__global__ void k_conv(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_off,
                       const float* __restrict__ base, const float* resid, float* out) {
    DF2_GEO(Geo);
    const int b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o)
        if (b % B - o >= 0)
            acc = fmaf(base[o * N + c] + dyn[(int64_t)b * CS + dyn_off + o * NG + c / 16], x[(int64_t)(b - o) * N + c],
                       acc);
    out[(int64_t)b * N + c] = resid != nullptr ? resid[(int64_t)b * N + c] + acc : acc;
}

// RMS norm over one head of 128 with gamma, then NeoX rope over all 128 dims at position pos (angle in double, reduced
// to [-pi, pi]); in place on x. A block of 128 per (row, head).
template <class Geo>
__device__ void norm_rope(float* x, const float* g, int pos) {
    DF2_GEO(Geo);
    __shared__ float y[HD];
    const int d = threadIdx.x;
    const float v = x[d];
    const float r = rsqrtf(block_sum(v * v) / HD + EPS);
    y[d] = v * r * g[d];
    __syncthreads();
    const int i = d & 63;
    double ang = (double)pos * pow(THETA, -2.0 * i / HD);
    ang -= 6.283185307179586 * rint(ang / 6.283185307179586);
    float s, c;
    sincosf((float)ang, &s, &c);
    x[d] = d < 64 ? y[d] * c - y[d + 64] * s : y[d] * c + y[d - 64] * s;
}

// each block's q and k heads (rows of QKV: q heads, k heads, v heads), at positions s + row of the block
template <class Geo>
__global__ void k_qk(float* qkv, const float* qn, const float* kn, const int* bm) {
    DF2_GEO(Geo);
    const int r = blockIdx.x, h = blockIdx.y;
    float* x = qkv + (int64_t)r * QKV + h * HD;
    norm_rope<Geo>(x, h < NH ? qn : kn, bm[4 * (r / B) + 2] + r % B);
}

// context rows: k (normed, roped) and v into the ring slot of each row's position; kv rows of [k heads | v heads]
template <class Geo>
__global__ void k_ring(float* kv, const float* kn, const int* meta, float* rk, float* rv) {
    DF2_GEO(Geo);
    const int r = blockIdx.x, h = blockIdx.y, p = meta[2] + r;
    float* k = kv + (int64_t)r * 2 * NKV * HD + h * HD;
    norm_rope<Geo>(k, kn, p);
    const int slot = p & (RING - 1);
    rk[((int64_t)h * RING + slot) * HD + threadIdx.x] = k[threadIdx.x];
    rv[((int64_t)h * RING + slot) * HD + threadIdx.x] = kv[(int64_t)r * 2 * NKV * HD + (NKV + h) * HD + threadIdx.x];
}

// Attention of each block's rows over the context rows of the window before the block in its session's ring (row r at
// position s + r sees positions in (s + r - WIN, s)) and all of the block's rows, in chunks of ACH keys of the list
// [context from s - WIN + 1, then the block], on the fp16 tensor cores with every operand split as hi + lo (fp16 each:
// products hi hi + lo hi + hi lo, about fp32). Grid block (chunk, kv head, group) holds the chunk's K and V in shared
// memory and takes the group's B rows x GH = NH / NKV q heads that read that kv head: 64 query rows, 16 a warp (row q:
// block row q / GH, head q % GH); scores, the softmax over the chunk and P V by mma, one partial (max, sum, P V) a
// query row for the merge.
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two values as fp16 pairs: hi = round(v), lo = round(v - hi)
__device__ __forceinline__ void split2(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - hf.x, b - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
__device__ __forceinline__ uint32_t pair(const __half* p0, const __half* p1) {
    const __half2 v = __halves2half2(*p0, *p1);
    return *reinterpret_cast<const uint32_t*>(&v);
}
template <class Geo>
__global__ void __launch_bounds__(128)
    k_attn_part(const float* __restrict__ qkv, Rings rings, const int* bm, float* __restrict__ part) {
    DF2_GEO(Geo);
    extern __shared__ __align__(16) __half sm[];
    __half *kh = sm, *kl = kh + ACH * AKS, *vh = kl + ACH * AKS, *vl = vh + ACH * AKS;
    const int g = blockIdx.z, gb = g * B, s = bm[4 * g + 2];
    const float* __restrict__ rk = rings.k[bm[4 * g]], * __restrict__ rv = rings.v[bm[4 * g]];
    const int ch = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int gr = lane >> 2, c = lane & 3;
    const int lo = max(0, s - WIN + 1), nctx = s - lo, nk = nctx + B, k0 = ch * ACH;
    if (k0 >= nk) return;
    // the chunk's K and V rows, all of a thread's loads issued before the stores
    {
        constexpr int PER = ACH * HD / 4 / 128;
        float4 kr[PER], vr[PER];
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int i = threadIdx.x + 128 * u, key = i / (HD / 4), d4 = i % (HD / 4), k = k0 + key;
            const bool in = k < nk;
            const float* kp = k < nctx ? rk + ((int64_t)kvh * RING + ((lo + k) & (RING - 1))) * HD
                                       : qkv + (int64_t)(gb + k - nctx) * QKV + (NH + kvh) * HD;
            const float* vp = k < nctx ? rv + ((int64_t)kvh * RING + ((lo + k) & (RING - 1))) * HD
                                       : qkv + (int64_t)(gb + k - nctx) * QKV + (NH + NKV + kvh) * HD;
            kr[u] = in ? reinterpret_cast<const float4*>(kp)[d4] : make_float4(0.f, 0.f, 0.f, 0.f);
            vr[u] = in ? reinterpret_cast<const float4*>(vp)[d4] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int i = threadIdx.x + 128 * u, key = i / (HD / 4), o = key * AKS + 4 * (i % (HD / 4));
            uint32_t *a = reinterpret_cast<uint32_t*>(kh + o), *b = reinterpret_cast<uint32_t*>(kl + o);
            split2(kr[u].x, kr[u].y, a[0], b[0]);
            split2(kr[u].z, kr[u].w, a[1], b[1]);
            a = reinterpret_cast<uint32_t*>(vh + o), b = reinterpret_cast<uint32_t*>(vl + o);
            split2(vr[u].x, vr[u].y, a[0], b[0]);
            split2(vr[u].z, vr[u].w, a[1], b[1]);
        }
    }
    // the warp's 16 query rows (scaled by 1/sqrt(HD)) as A fragments: rows q0 + gr and q0 + gr + 8
    const int qa = 16 * w + gr, qb = qa + 8;
    const float* qpa = qkv + (int64_t)(gb + qa / GH) * QKV + (kvh * GH + qa % GH) * HD;
    const float* qpb = qkv + (int64_t)(gb + qb / GH) * QKV + (kvh * GH + qb % GH) * HD;
    const float sc = rsqrtf((float)HD);
    uint32_t qh[HD / 16][4], ql[HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
        const int d = 16 * kk + 2 * c;
        split2(qpa[d] * sc, qpa[d + 1] * sc, qh[kk][0], ql[kk][0]);
        split2(qpb[d] * sc, qpb[d + 1] * sc, qh[kk][1], ql[kk][1]);
        split2(qpa[d + 8] * sc, qpa[d + 9] * sc, qh[kk][2], ql[kk][2]);
        split2(qpb[d + 8] * sc, qpb[d + 9] * sc, qh[kk][3], ql[kk][3]);
    }
    __syncthreads();
    // scores: 8 n-tiles of 8 keys
    float S[ACH / 8][4];
#pragma unroll
    for (int nt = 0; nt < ACH / 8; ++nt) {
        S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;
        const int o = (nt * 8 + gr) * AKS + 2 * c;
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            const uint32_t h0 = *reinterpret_cast<const uint32_t*>(kh + o + 16 * kk),
                           h1 = *reinterpret_cast<const uint32_t*>(kh + o + 16 * kk + 8),
                           l0 = *reinterpret_cast<const uint32_t*>(kl + o + 16 * kk),
                           l1 = *reinterpret_cast<const uint32_t*>(kl + o + 16 * kk + 8);
            mma_f16(S[nt], qh[kk], h0, h1);
            mma_f16(S[nt], ql[kk], h0, h1);
            mma_f16(S[nt], qh[kk], l0, l1);
        }
    }
    // visibility, then each row's max and sum over the chunk (the 4 lanes of a row hold its 64 keys)
    const int ra = qa / GH, rb = qb / GH;  // block rows
    float ma = -INFINITY, mb = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < ACH / 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + nt * 8 + 2 * c + (i & 1), r = i < 2 ? ra : rb;
            const bool vis = k < nk && (k >= nctx || lo + k > s + r - WIN);
            S[nt][i] = vis ? S[nt][i] : -INFINITY;
            if (i < 2)
                ma = fmaxf(ma, S[nt][i]);
            else
                mb = fmaxf(mb, S[nt][i]);
        }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    }
    float la = 0.0f, lb = 0.0f;
#pragma unroll
    for (int nt = 0; nt < ACH / 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float m = i < 2 ? ma : mb;
            const float p = S[nt][i] == -INFINITY ? 0.0f : __expf(S[nt][i] - m);
            S[nt][i] = p;
            if (i < 2)
                la += p;
            else
                lb += p;
        }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        la += __shfl_xor_sync(0xffffffffu, la, o);
        lb += __shfl_xor_sync(0xffffffffu, lb, o);
    }
    // P V: the scores' accumulators of n-tiles 2j, 2j + 1 are the A fragment of k-step j
    float O[HD / 8][4] = {};
#pragma unroll
    for (int j = 0; j < ACH / 16; ++j) {
        uint32_t ph[4], pl[4];
        split2(S[2 * j][0], S[2 * j][1], ph[0], pl[0]);
        split2(S[2 * j][2], S[2 * j][3], ph[1], pl[1]);
        split2(S[2 * j + 1][0], S[2 * j + 1][1], ph[2], pl[2]);
        split2(S[2 * j + 1][2], S[2 * j + 1][3], ph[3], pl[3]);
        const int o = (16 * j + 2 * c) * AKS + gr;
#pragma unroll
        for (int dt = 0; dt < HD / 8; ++dt) {
            const int x = o + 8 * dt;
            const uint32_t h0 = pair(vh + x, vh + x + AKS), h1 = pair(vh + x + 8 * AKS, vh + x + 9 * AKS),
                           l0 = pair(vl + x, vl + x + AKS), l1 = pair(vl + x + 8 * AKS, vl + x + 9 * AKS);
            mma_f16(O[dt], ph, h0, h1);
            mma_f16(O[dt], pl, h0, h1);
            mma_f16(O[dt], ph, l0, l1);
        }
    }
    // the partials: rows qa (O[..][0..1]) and qb (O[..][2..3]), dims 8 dt + 2c, + 1
    float* pa_out = part + (((int64_t)ch * NH + kvh * GH + qa % GH) * BR + gb + ra) * (HD + 2);
    float* pb_out = part + (((int64_t)ch * NH + kvh * GH + qb % GH) * BR + gb + rb) * (HD + 2);
    if (c == 0) pa_out[0] = ma, pa_out[1] = la, pb_out[0] = mb, pb_out[1] = lb;
#pragma unroll
    for (int dt = 0; dt < HD / 8; ++dt) {
        const int d = 8 * dt + 2 * c;
        pa_out[2 + d] = O[dt][0], pa_out[3 + d] = O[dt][1];
        pb_out[2 + d] = O[dt][2], pb_out[3 + d] = O[dt][3];
    }
}

template <class Geo>
__global__ void k_attn_merge(const float* __restrict__ part, const int* bm, float* __restrict__ out) {
    DF2_GEO(Geo);
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x, s = bm[4 * (r / B) + 2];
    const int nk = s - max(0, s - WIN + 1) + B, nch = (nk + ACH - 1) / ACH;
    auto at = [&](int ch) { return part + (((int64_t)ch * NH + h) * BR + r) * (HD + 2); };
    float M = -INFINITY;
    for (int ch = 0; ch < nch; ++ch) M = fmaxf(M, at(ch)[0]);
    float L = 0.0f, o = 0.0f;
    for (int ch = 0; ch < nch; ++ch) {
        const float* p = at(ch);
        const float wgt = p[0] == -INFINITY ? 0.0f : __expf(p[0] - M);
        L += p[1] * wgt;
        o = fmaf(p[2 + d], wgt, o);
    }
    out[(int64_t)r * NH * HD + h * HD + d] = o / L;
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}
// The 16 best of a warp's sorted per-lane lists (best first) to ov, oi (indices through map when given): 16 times the
// warp's best head, which its lane drops
template <int P>
__device__ __forceinline__ void warp_top16(float (&v)[P], int (&ix)[P], int lane, float* ov, int* oi,
                                           const int32_t* map = nullptr) {
    for (int k = 0; k < TOPK; ++k) {
        float bv = v[0];
        int bi = ix[0], bl = lane;
        for (int o = 16; o > 0; o >>= 1) {
            const float xv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int xi = __shfl_xor_sync(0xffffffffu, bi, o), xl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (better(xv, xi, bv, bi)) bv = xv, bi = xi, bl = xl;
        }
        if (lane == 0) ov[k] = bv, oi[k] = map != nullptr ? map[bi] : bi;
        if (lane == bl) {
#pragma unroll
            for (int j = 0; j + 1 < P; ++j) v[j] = v[j + 1], ix[j] = ix[j + 1];
            v[P - 1] = -INFINITY, ix[P - 1] = 0x7fffffff;
        }
    }
}
template <int P>
__device__ __forceinline__ void insert(float (&v)[P], int (&ix)[P], float x, int xi) {
#pragma unroll
    for (int j = 0; j < P; ++j)
        if (better(x, xi, v[j], ix[j])) {
            const float tv = v[j];
            const int ti = ix[j];
            v[j] = x, ix[j] = xi;
            x = tv, xi = ti;
        }
}

// The 16 largest of n <= 2048 values (ties to the lower index) of block (row, part): values v + (row * parts + part) *
// n with indices idx (null: part * n + i); out[(row * parts + part)][16], indices mapped through map when given. A
// thread sorts its 8 values, each warp takes its 16 best, then warp 0 the block's from the warps' 128.
__global__ void __launch_bounds__(256)
    k_top16(const float* __restrict__ v, const int32_t* __restrict__ idx, int n, const int32_t* __restrict__ map,
            float* __restrict__ ov, int32_t* __restrict__ oi) {
    __shared__ float cv[8 * TOPK];
    __shared__ int ci[8 * TOPK];
    const int64_t blk = (int64_t)blockIdx.x * gridDim.y + blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    v += blk * n;
    if (idx != nullptr) idx += blk * n;
    float lv[8];
    int li[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lv[j] = -INFINITY, li[j] = 0x7fffffff;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = t + 256 * u;
        if (i < n) insert(lv, li, v[i], idx != nullptr ? idx[i] : (int)blockIdx.y * n + i);
    }
    warp_top16(lv, li, lane, cv + w * TOPK, ci + w * TOPK);
    __syncthreads();
    if (w != 0) return;
    float bv[4];
    int bi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bv[j] = -INFINITY, bi[j] = 0x7fffffff;
#pragma unroll
    for (int u = 0; u < 4; ++u) insert(bv, bi, cv[lane + 32 * u], ci[lane + 32 * u]);
    warp_top16(bv, bi, lane, ov + blk * TOPK, oi + blk * TOPK, map);
}

// The selector's walk over block blockIdx.x's draft rows (rows 1 .. ND of it): draft row i scores each of its 16
// candidates as its logit plus succ[cand] . (pred[prev] * hp[i]) and moves on with one of them. Greedy (the group's
// seed bm[4 g + 3] zero): the best, its probability q 1. Sampled: a draw from q, the softmax of the scores at the
// group's temperature cut to its top-k and top-p (samp[4 g ..]: temperature, top-p, top-k), with the uniform
// hash(seed, i), after a greedy walk (gd, gp: drafts and probs that do not depend on the draws). Per session: the ND
// drafts, probs (the best one's softmax probability at temperature 1: how sure the drafter is), q of each draft and
// every candidate's q (cq, tokens ct; 0 off the cut).
__device__ __forceinline__ float hash_uniform(uint32_t seed, int i) {
    uint64_t x = ((uint64_t)seed << 32 | (uint32_t)i) + 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}
template <class Geo>
__global__ void __launch_bounds__(256)
    k_select(const float* __restrict__ hp, const float* __restrict__ val, const int32_t* __restrict__ tok,
             const __nv_bfloat16* __restrict__ pred, const __nv_bfloat16* __restrict__ succ, const int* bm,
             const float* samp, int32_t* drafts, float* probs, float* dq, int32_t* ct, float* cq, int32_t* gd,
             float* gp) {
    DF2_GEO(Geo);
    __shared__ float vp[RANK], sc[TOPK];
    __shared__ int prev;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, g = blockIdx.x;
    const uint32_t seed = (uint32_t)bm[4 * g + 3];
    hp += (int64_t)(g * B + 1) * RANK;
    val += (int64_t)(g * B + 1) * TOPK;
    tok += (int64_t)(g * B + 1) * TOPK;
    const int so = ND * bm[4 * g];
    drafts += so, probs += so, dq += so, ct += so * TOPK, cq += so * TOPK, gd += so, gp += so;
    for (int pass = seed == 0; pass < 2; ++pass) {
        for (int i = 0; i < ND; ++i) {
            if (t == 0 && i == 0) prev = bm[4 * g + 1];
            __syncthreads();
            vp[t] = __bfloat162float(pred[(int64_t)prev * RANK + t]) * hp[i * RANK + t];
            __syncthreads();
            for (int j = 2 * w; j < 2 * w + 2; ++j) {
                const __nv_bfloat16* sr = succ + (int64_t)tok[i * TOPK + j] * RANK;
                float a = 0.0f;
                for (int e = lane; e < RANK; e += 32) a = fmaf(__bfloat162float(sr[e]), vp[e], a);
                a = warp_sum(a);
                if (lane == 0) sc[j] = val[i * TOPK + j] + a;
            }
            __syncthreads();
            if (t == 0) {
                int ord[TOPK];
                for (int j = 0; j < TOPK; ++j) {  // the candidates by score, the best first (ties to the lower index)
                    int k = j;
                    for (; k > 0 && sc[ord[k - 1]] < sc[j]; --k) ord[k] = ord[k - 1];
                    ord[k] = j;
                }
                const int bj = ord[0];
                float z = 0.0f;
                for (int j = 0; j < TOPK; ++j) z += __expf(sc[j] - sc[bj]);
                float q[TOPK] = {};
                int pick = bj;
                if (pass == 0) {
                    gd[i] = tok[i * TOPK + bj], gp[i] = 1.0f / z, prev = gd[i];
                    continue;
                }
                probs[i] = 1.0f / z;
                if (seed == 0) {
                    q[bj] = 1.0f;
                } else {
                    const float temp = samp[4 * g], top_p = samp[4 * g + 1];
                    const int top_k = min(max((int)samp[4 * g + 2], 1), TOPK);
                    float e[TOPK], ze = 0.0f;
                    for (int j = 0; j < top_k; ++j) ze += e[j] = __expf((sc[ord[j]] - sc[bj]) / temp);
                    float c = 0.0f;
                    int n = 0;
                    while (n < top_k) {
                        c += e[n] / ze;
                        ++n;
                        if (c >= top_p) break;
                    }
                    float u = hash_uniform(seed, i) * c;
                    pick = ord[n - 1];
                    for (int j = 0; j < n; ++j) {
                        q[ord[j]] = e[j] / ze / c;
                        if (u >= 0.0f && (u -= e[j] / ze) < 0.0f) pick = ord[j];
                    }
                }
                drafts[i] = tok[i * TOPK + pick];
                dq[i] = q[pick];
                for (int j = 0; j < TOPK; ++j) ct[i * TOPK + j] = tok[i * TOPK + j], cq[i * TOPK + j] = q[j];
                prev = drafts[i];
            }
        }
    }
}

// captures `record` on the drafter's stream into *g once
template <class F>
void capture(cudaStream_t ds, cudaGraphExec_t* g, F record) {
    if (*g != nullptr) return;
    cudaGraph_t gr;
    ck(cudaStreamBeginCapture(ds, cudaStreamCaptureModeThreadLocal), "capture");
    record();
    ck(cudaStreamEndCapture(ds, &gr), "end capture");
    ck(cudaGraphInstantiate(g, gr, 0), "instantiate");
    cudaGraphDestroy(gr);
}

template <class Geo>
struct Core {
    static constexpr int N = Geo::N, NH = Geo::NH, NKV = Geo::NKV, FF = Geo::FF, B = Geo::B, MAXS = Geo::MAXS;
    static constexpr int NG = N / 16, CS = 4 * NG, QKV = (NH + 2 * NKV) * HD, ND = B - 1, BR = MAXS * B;
    static constexpr int TOPP = Geo::TOPP, AMAXCH = (WIN - 1 + B + ACH - 1) / ACH;
    static constexpr double THETA = Geo::THETA;
    static constexpr float EPS = Geo::EPS;
    static_assert(B * (NH / NKV) == 64, "4 warps of 16 query rows");
    static_assert(MAXS <= kMaxRings, "the rings a draft reads");
    using Q = DraftQT<ND>;
    Df2Pack pack;
    std::vector<int> taps;
    int mask = 0, nvocab = 0;
    bool head_q8 = false;  // the target's whole Q8_0 head (borrowed), else Q6_K rows of the draft vocabulary
    const uint8_t* embd;
    int embd_type;
    uint64_t embd_rb;
    // a tiled matrix and its format (q8_0, or iq4_nl: pack_iq4nl.py; the drafter's precision, which its drafts' kept
    // rate may feel but the output does not, the target checking every draft)
    struct Mat {
        uint8_t* w = nullptr;
        bool nl = false;
        int64_t rows = 0;
        int K = 0;
    };
    struct Layer {
        Mat akp, mkp, qkv, o, gu, down;
        float *in_ln, *post_ln, *qn, *kn, *abase, *mbase;
        float *rk[MAXS] = {}, *rv[MAXS] = {};  // each open session's K/V ring
    };
    Layer Ls[L];
    Mat fc, hp;
    const uint8_t* head = nullptr;
    float *hidden_norm, *norm;
    __nv_bfloat16 *pred, *succ;
    const int32_t* vocab = nullptr;  // the draft vocabulary's ids (null: every token, in order)
    QAct qt, qa, qb;                 // qb: rows MAXR .. of a draft of more than two blocks
    float *fcy, *cxn, *kvy, *h, *xn, *dyn, *xc, *qkvy, *att, *o, *gu, *mlp, *fn, *logits, *partv, *topv, *hsel, *probs,
        *apart;
    int32_t *parti, *topt, *drafts;  // drafts and probs: ND per session
    float *dq, *cq;                  // q of each draft, of each draft row's candidates (TOPK a row)
    int32_t* ct;                     // each draft row's candidates
    int32_t* gd;                     // the greedy walk's drafts (a sampled draft's), probs in gp
    float* gp;
    float *samp = nullptr, *h_samp = nullptr;  // each group's temperature, top-p, top-k (4 floats a group)
    // each session's round scalars on the device (4 a session: [0] anchor, [1] its position, [2] the first context
    // row's position), staged through pinned memory; the drafter's own stream and, per session, the graphs of a draft
    // and of a context update of n rows
    // and a draft's groups (bm, 4 ints a group), likewise
    int sessions = 1;
    // h_out: drafts, probs, then dq, ct and cq (floats as int32 bits)
    int32_t *meta = nullptr, *h_meta = nullptr, *h_out = nullptr;
    int32_t *bm = nullptr, *h_bm = nullptr;
    cudaStream_t ds = nullptr;
    cudaEvent_t in = nullptr, out = nullptr, staged = nullptr;
    // a context update stages its meta in a slot of its own (kRing in turn), so the host never waits for an earlier
    // update to reach its copy: a prompt's next chunk is prepared while the last one runs
    static constexpr int kRing = 64;
    int32_t* h_ring = nullptr;
    cudaEvent_t ring_ev[kRing] = {};
    int ring_at = 0;
    cudaGraphExec_t draft_graph[MAXS + 1] = {}, ctx_graph[MAXS][MAXR + 1] = {};
    float* ctx_in = nullptr;  // the context rows' taps, copied in for the graph

    void record_context(int n, int sl);
    void record_draft(int G);
    // y[r][o] = W[o] . x[r] for the R rows of x quantized by quant (in halves of MAXR rows)
    void quant(const float* x, int R, int K, bool swiglu = false);
    void mm(const Mat& W, int rows, int K, int R, float* y);
    // runs `g` on the drafter's stream after the caller's stream reaches here, with session sl's meta from h_meta (and
    // n rows of taps copied in first when given), or with the draft groups when sl < 0; then the caller's stream waits
    // for it
    void run(cudaGraphExec_t g, cudaStream_t st, int sl, const float* taps = nullptr, int n = 0,
             const int32_t* h_src = nullptr, cudaEvent_t copied = nullptr);
    // the public operations (Drafter's, which see)
    void load(const DrafterTarget& tg, int n_sessions);
    void open(int slot);
    void close(int slot);
    uint64_t session_bytes() const;
    void save_rings(int slot, void* host);
    void load_rings(int slot, const void* host);
    uint64_t draft_bytes() const;
    void warm();
    void context(const float* taps, int n, int pos0, cudaStream_t st, int slot);
    void draft_batch(const int* slots, const int* anchors, const int* s, int G, const DraftSampling* sampling);
    void read(int32_t* drafts, float* probs, int slot, Q* q);

    std::vector<void*> owned;  // every device allocation but the rings, freed with the drafter
    // the graphs that hold session sl's rings (its context steps and every draft)
    void drop_graphs(int sl) {
        for (auto& g : ctx_graph[sl])
            if (g != nullptr) cudaGraphExecDestroy(g), g = nullptr;
        for (auto& g : draft_graph)
            if (g != nullptr) cudaGraphExecDestroy(g), g = nullptr;
    }

    explicit Core(const std::string& path) : pack(path) {}
    ~Core() {
        for (auto& gs : ctx_graph)
            for (auto g : gs)
                if (g != nullptr) cudaGraphExecDestroy(g);
        for (auto g : draft_graph)
            if (g != nullptr) cudaGraphExecDestroy(g);
        for (cudaEvent_t e : {in, out, staged})
            if (e != nullptr) cudaEventDestroy(e);
        if (ds != nullptr) cudaStreamDestroy(ds);
        if (h_meta != nullptr) cudaFreeHost(h_meta);
        if (h_ring != nullptr) cudaFreeHost(h_ring);
        for (cudaEvent_t e : ring_ev)
            if (e != nullptr) cudaEventDestroy(e);
        if (h_bm != nullptr) cudaFreeHost(h_bm);
        if (h_out != nullptr) cudaFreeHost(h_out);
        if (h_samp != nullptr) cudaFreeHost(h_samp);
        for (void* p : owned) cudaFree(p);
        for (auto& y : Ls)
            for (int sl = 0; sl < MAXS; ++sl) cudaFree(y.rk[sl]), cudaFree(y.rv[sl]);
    }
    template <class P>
    P* dalloc(size_t n) {
        P* p = nullptr;
        ck(cudaMalloc(&p, n * sizeof(P)), "alloc");
        owned.push_back(p);
        return p;
    }

    float* f32(const std::string& name, int64_t elems) {
        const Df2Tensor& t = pack.need(name);
        if (t.dtype != "f32" || t.rows * t.cols != elems) throw std::runtime_error("drafter: unexpected " + name);
        float* d = dalloc<float>(elems);
        ck(cudaMemcpy(d, pack.data(t), t.bytes, cudaMemcpyHostToDevice), name.c_str());
        return d;
    }
    static uint64_t tiled(int64_t rows, int K, bool nl) {
        return nl ? tiled_iq4nl_bytes(rows, K) : tiled_q8_bytes(rows, K);
    }
    static uint64_t bytes(const Mat& m) { return tiled(m.rows, m.K, m.nl); }
    void mv(const uint8_t* W, bool nl, int rows, int K, const QAct& a, float* y) {
        (nl ? mmv_iq4nl : mmv_q8)(W, rows, K, a, y, ds);
    }
    // matrices stacked by rows (the same K and format), tiled
    Mat mat(const std::vector<std::string>& names, int K) {
        std::vector<uint8_t> raw;
        Mat m;
        m.K = K;
        m.nl = pack.need(names[0]).dtype == "iq4_nl";
        for (const auto& name : names) {
            const Df2Tensor& t = pack.need(name);
            if (t.dtype != (m.nl ? "iq4_nl" : "q8_0") || t.cols != K)
                throw std::runtime_error("drafter: unexpected " + name);
            raw.insert(raw.end(), pack.data(t), pack.data(t) + t.bytes);
            m.rows += t.rows;
        }
        uint8_t* r = nullptr;
        ck(cudaMalloc(&r, raw.size()), "upload");
        m.w = dalloc<uint8_t>(bytes(m));
        ck(cudaMemcpy(r, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload");
        (m.nl ? tile_iq4nl : tile_q8)(r, m.rows, K, m.w, nullptr);
        ck(cudaDeviceSynchronize(), "tile");
        cudaFree(r);
        return m;
    }
};

template <class Geo>
void Core<Geo>::load(const DrafterTarget& tg, int n_sessions) {
    if (n_sessions < 1 || n_sessions > MAXS) throw std::runtime_error("drafter: too many sessions");
    sessions = n_sessions;
    const Df2Pack& pk = pack;
    if (pk.cfg_int("hidden") != N || pk.cfg_int("layers") != L || pk.cfg_int("heads") != NH ||
        pk.cfg_int("kv_heads") != NKV || pk.cfg_int("head_dim") != HD || pk.cfg_int("inter") != FF ||
        pk.cfg_int("window") != WIN || pk.cfg_int("block") != B || pk.cfg_int("conv_group") != N / NG ||
        pk.cfg_int("conv_kernel") != 2 || pk.cfg_int("rank") != RANK || pk.cfg_int("top_k") != TOPK ||
        pk.cfg_float("rope_theta") != THETA || std::fabs(pk.cfg_float("eps") - EPS) > 1e-12)
        throw std::runtime_error("drafter: the pack's geometry is not the one this drafter is built for");
    taps = pk.cfg_ints("taps");
    if ((int)taps.size() != NTAP) throw std::runtime_error("drafter: expected 5 taps");
    mask = pk.cfg_int("mask_token");
    embd = tg.embd;
    embd_type = tg.embd_type;
    embd_rb = tg.embd_row_bytes;
    fc = mat({"fc.weight"}, NTAP * N);
    hidden_norm = f32("hidden_norm.weight", N);
    norm = f32("norm.weight", N);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& y = Ls[l];
        y.akp = mat({p + "attention_conv.kernel_projection.weight"}, N);
        y.mkp = mat({p + "mlp_conv.kernel_projection.weight"}, N);
        y.qkv = mat({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, N);
        y.o = mat({p + "self_attn.o_proj.weight"}, NH * HD);
        y.gu = mat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, N);
        y.down = mat({p + "mlp.down_proj.weight"}, FF);
        y.in_ln = f32(p + "input_layernorm.weight", N);
        y.post_ln = f32(p + "post_attention_layernorm.weight", N);
        y.qn = f32(p + "self_attn.q_norm.weight", HD);
        y.kn = f32(p + "self_attn.k_norm.weight", HD);
        y.abase = f32(p + "attention_conv.base_kernel", 4 * N);
        y.mbase = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    for (int sl = 0; sl < sessions; ++sl) open(sl);
    hp = mat({"candidate_selector.hidden_projection.weight"}, N);
    for (auto [dst, name] : {std::pair<__nv_bfloat16**, const char*>{&pred, "candidate_selector.predecessor_codebook"},
                             {&succ, "candidate_selector.successor_codebook"}}) {
        const Df2Tensor& t = pk.need(name);
        if (t.dtype != "bf16" || t.cols != RANK) throw std::runtime_error(std::string("drafter: unexpected ") + name);
        *dst = dalloc<__nv_bfloat16>((size_t)t.rows * RANK);
        ck(cudaMemcpy(*dst, pk.data(t), t.bytes, cudaMemcpyHostToDevice), name);
    }
    if (tg.head_q8 != nullptr) {
        // the target's own tiled Q8_0 head, every token a candidate
        head = tg.head_q8, head_q8 = true, nvocab = tg.head_rows, vocab = nullptr;
        if (nvocab % TOPP != 0 || nvocab / TOPP > 2048)
            throw std::runtime_error("drafter: the head does not split into the drafter's parts");
    } else {
        // the head rows of the draft vocabulary, gathered from the target's GGUF and tiled
        std::FILE* vf = std::fopen(tg.vocab_file.c_str(), "rb");
        if (vf == nullptr) throw std::runtime_error("drafter: cannot open " + tg.vocab_file);
        std::vector<int32_t> ids;
        int32_t id;
        while (std::fread(&id, 4, 1, vf) == 1) ids.push_back(id);
        std::fclose(vf);
        const TensorInfo& ht = tg.gguf->need("output.weight");
        if (ht.type != TensorType::Q6_K || ht.shape[0] != N || ids.empty() || ids.size() % 16 != 0)
            throw std::runtime_error("drafter: the head or the draft vocabulary is not what it expects");
        const uint64_t rb = (uint64_t)N / 256 * 210;
        std::vector<uint8_t> rows(ids.size() * rb);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= ht.shape[1])
                throw std::runtime_error("drafter: draft vocabulary id out of range");
            std::memcpy(rows.data() + i * rb, tg.gguf->data(ht) + (uint64_t)ids[i] * rb, rb);
        }
        nvocab = (int)ids.size();
        if (nvocab % TOPP != 0) throw std::runtime_error("drafter: the draft vocabulary must split into its parts");
        uint8_t* raw = nullptr;
        ck(cudaMalloc(&raw, rows.size()), "head rows");
        ck(cudaMemcpy(raw, rows.data(), rows.size(), cudaMemcpyHostToDevice), "head rows");
        uint8_t* rows_tiled = dalloc<uint8_t>(tiled_q6k_bytes(nvocab, N));
        tile_q6k(raw, nvocab, N, rows_tiled, nullptr);
        head = rows_tiled;
        ck(cudaDeviceSynchronize(), "head tile");
        cudaFree(raw);
        int32_t* v = dalloc<int32_t>(ids.size());
        ck(cudaMemcpy(v, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "vocab");
        vocab = v;
    }
    qt.frag = dalloc<uint4>(qact_frag_bytes(NTAP * N) / 16);
    qt.scale = dalloc<float4>(qact_scale_bytes(NTAP * N) / 16);
    for (QAct* q : {&qa, &qb}) {
        q->frag = dalloc<uint4>(qact_frag_bytes(FF) / 16);
        q->scale = dalloc<float4>(qact_scale_bytes(FF) / 16);
    }
    fcy = dalloc<float>(MAXR * N);
    cxn = dalloc<float>(MAXR * N);
    kvy = dalloc<float>(MAXR * 2 * NKV * HD);
    h = dalloc<float>(BR * N);
    xn = dalloc<float>(BR * N);
    dyn = dalloc<float>(BR * CS);
    xc = dalloc<float>(BR * N);
    qkvy = dalloc<float>(BR * QKV);
    att = dalloc<float>(BR * NH * HD);
    o = dalloc<float>(BR * N);
    gu = dalloc<float>(BR * 2 * FF);
    mlp = dalloc<float>(BR * N);
    fn = dalloc<float>(BR * N);
    logits = dalloc<float>((size_t)BR * nvocab);
    partv = dalloc<float>(BR * TOPP * TOPK);
    apart = dalloc<float>((size_t)AMAXCH * NH * BR * (HD + 2));
    parti = dalloc<int32_t>(BR * TOPP * TOPK);
    topv = dalloc<float>(BR * TOPK);
    topt = dalloc<int32_t>(BR * TOPK);
    hsel = dalloc<float>(BR * RANK);
    drafts = dalloc<int32_t>((size_t)MAXS * ND);
    probs = dalloc<float>((size_t)MAXS * ND);
    dq = dalloc<float>((size_t)MAXS * ND);
    ct = dalloc<int32_t>((size_t)MAXS * ND * TOPK);
    cq = dalloc<float>((size_t)MAXS * ND * TOPK);
    gd = dalloc<int32_t>((size_t)MAXS * ND);
    gp = dalloc<float>((size_t)MAXS * ND);
    samp = dalloc<float>(4 * MAXS);
    meta = dalloc<int32_t>(4 * MAXS);
    bm = dalloc<int32_t>(4 * MAXS);
    ctx_in = dalloc<float>((size_t)MAXR * NTAP * N);
    ck(cudaMallocHost(&h_meta, 4 * MAXS * sizeof(int32_t)), "pinned");
    ck(cudaMallocHost(&h_ring, 4 * kRing * sizeof(int32_t)), "pinned");
    for (cudaEvent_t& e : ring_ev) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    ck(cudaMallocHost(&h_bm, 4 * MAXS * sizeof(int32_t)), "pinned");
    ck(cudaMallocHost(&h_out, (5 + 2 * TOPK) * ND * sizeof(int32_t)), "pinned");
    ck(cudaMallocHost(&h_samp, 4 * MAXS * sizeof(float)), "pinned");
    ck(cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking), "stream");
    ck(cudaFuncSetAttribute(k_attn_part<Geo>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ASMEM), "attention");
    for (cudaEvent_t* e : {&in, &out, &staged}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
}

template <class Geo>
void Core<Geo>::open(int slot) {
    if (slot < 0 || slot >= sessions) throw std::runtime_error("drafter: no such session");
    if (Ls[0].rk[slot] != nullptr) return;
    ck(cudaStreamSynchronize(ds), "open");
    const size_t n = (size_t)NKV * RING * HD * sizeof(float);
    for (auto& y : Ls)
        for (float** r : {&y.rk[slot], &y.rv[slot]}) {
            ck(cudaMalloc(r, n), "ring");
            ck(cudaMemset(*r, 0, n), "ring");
        }
    drop_graphs(slot);
}
template <class Geo>
void Core<Geo>::close(int slot) {
    if (slot < 0 || slot >= sessions) throw std::runtime_error("drafter: no such session");
    ck(cudaStreamSynchronize(ds), "close");
    for (auto& y : Ls)
        for (float** r : {&y.rk[slot], &y.rv[slot]}) {
            ck(cudaFree(*r), "ring");
            *r = nullptr;
        }
    drop_graphs(slot);
}
template <class Geo>
uint64_t Core<Geo>::session_bytes() const {
    return (uint64_t)L * 2 * NKV * RING * HD * sizeof(float);
}
// session slot's rings to host memory (session_bytes(): each layer's K ring then its V ring) and back, after the
// drafter's queued work: a conversation parked and taken up again drafts from its own context
template <class Geo>
void Core<Geo>::save_rings(int slot, void* host) {
    if (slot < 0 || slot >= sessions || Ls[0].rk[slot] == nullptr) throw std::runtime_error("drafter: no open session");
    ck(cudaStreamSynchronize(ds), "save rings");
    const size_t n = (size_t)NKV * RING * HD * sizeof(float);
    auto* h = static_cast<uint8_t*>(host);
    for (auto& y : Ls)
        for (const float* r : {y.rk[slot], y.rv[slot]})
            ck(cudaMemcpy(h, r, n, cudaMemcpyDeviceToHost), "save rings"), h += n;
}
template <class Geo>
void Core<Geo>::load_rings(int slot, const void* host) {
    if (slot < 0 || slot >= sessions || Ls[0].rk[slot] == nullptr) throw std::runtime_error("drafter: no open session");
    ck(cudaStreamSynchronize(ds), "load rings");
    const size_t n = (size_t)NKV * RING * HD * sizeof(float);
    const auto* h = static_cast<const uint8_t*>(host);
    for (auto& y : Ls)
        for (float* r : {y.rk[slot], y.rv[slot]}) ck(cudaMemcpy(r, h, n, cudaMemcpyHostToDevice), "load rings"), h += n;
}

template <class Geo>
uint64_t Core<Geo>::draft_bytes() const {
    uint64_t b = bytes(fc) + bytes(hp) + (head_q8 ? tiled_q8_bytes(nvocab, N) : tiled_q6k_bytes(nvocab, N));
    for (const auto& y : Ls)
        for (const Mat* m : {&y.akp, &y.mkp, &y.qkv, &y.o, &y.gu, &y.down}) b += bytes(*m);
    return b;
}
template <class Geo>
void Core<Geo>::record_context(int n, int sl) {
    const int32_t* meta = this->meta + 4 * sl;
    quantize_act(ctx_in, n, NTAP * N, qt, ds);
    mv(fc.w, fc.nl, N, NTAP * N, qt, fcy);
    k_rms<Geo><<<n, 256, 0, ds>>>(fcy, hidden_norm, cxn);
    quantize_act(cxn, n, N, qa, ds);
    for (int l = 0; l < L; ++l) {
        const Layer& y = Ls[l];
        // the k and v rows of the stacked q/k/v matrix: tiles NH * HD / 8 onward
        mv(y.qkv.w + tiled(NH * HD, N, y.qkv.nl), y.qkv.nl, 2 * NKV * HD, N, qa, kvy);
        k_ring<Geo><<<dim3(n, NKV), HD, 0, ds>>>(kvy, y.kn, meta, y.rk[sl], y.rv[sl]);
    }
    check("context");
}

template <class Geo>
void Core<Geo>::quant(const float* x, int R, int K, bool swiglu) {
    for (int r = 0; r < R; r += MAXR) {
        QAct& q = r == 0 ? qa : qb;
        const int n = std::min(MAXR, R - r);
        if (swiglu)
            quantize_act_batch(x + (int64_t)r * 2 * K, n, K, q, nullptr, 1, 0, true, ds);
        else
            quantize_act(x + (int64_t)r * K, n, K, q, ds);
    }
}
template <class Geo>
void Core<Geo>::mm(const Mat& W, int rows, int K, int R, float* y) {
    if (R > MAXR)
        (W.nl ? mmv_iq4nl_pair : mmv_q8_pair)(W.w, rows, K, qa, qb, y, y + (int64_t)MAXR * rows, ds);
    else
        mv(W.w, W.nl, rows, K, qa, y);
}

// a draft of G groups (one session's block each): the blocks' rows together through every layer, the head and top 16
// of every row, then each session's selector walk
template <class Geo>
void Core<Geo>::record_draft(int G) {
    const int R = G * B;
    k_embed<Geo><<<dim3(R, N / 256), 256, 0, ds>>>(embd, embd_type, embd_rb, bm, mask, h);
    k_rms<Geo><<<R, 256, 0, ds>>>(h, Ls[0].in_ln, xn);
    for (int l = 0; l < L; ++l) {
        const Layer& y = Ls[l];
        const float* next = l + 1 < L ? Ls[l + 1].in_ln : norm;
        Rings rings{};
        for (int i = 0; i < MAXS; ++i) rings.k[i] = y.rk[i], rings.v[i] = y.rv[i];
        quant(xn, R, N);
        mm(y.akp, CS, N, R, dyn);
        k_conv<Geo><<<dim3(R, N / 256), 256, 0, ds>>>(xn, dyn, 0, y.abase, nullptr, xc);
        quant(xc, R, N);
        mm(y.qkv, QKV, N, R, qkvy);
        k_qk<Geo><<<dim3(R, NH + NKV), HD, 0, ds>>>(qkvy, y.qn, y.kn, bm);
        k_attn_part<Geo><<<dim3(AMAXCH, NKV, R / B), 128, ASMEM, ds>>>(qkvy, rings, bm, apart);
        k_attn_merge<Geo><<<dim3(NH, R), HD, 0, ds>>>(apart, bm, att);
        quant(att, R, NH * HD);
        mm(y.o, N, NH * HD, R, o);
        k_conv<Geo><<<dim3(R, N / 256), 256, 0, ds>>>(o, dyn, CS / 2, y.abase + 2 * N, h, h);
        k_rms<Geo><<<R, 256, 0, ds>>>(h, y.post_ln, xn);
        quant(xn, R, N);
        mm(y.mkp, CS, N, R, dyn);
        k_conv<Geo><<<dim3(R, N / 256), 256, 0, ds>>>(xn, dyn, 0, y.mbase, nullptr, xc);
        quant(xc, R, N);
        mm(y.gu, 2 * FF, N, R, gu);
        quant(gu, R, FF, true);
        mm(y.down, N, FF, R, mlp);
        k_conv<Geo><<<dim3(R, N / 256), 256, 0, ds>>>(mlp, dyn, CS / 2, y.mbase + 2 * N, h, h);
        k_rms<Geo><<<R, 256, 0, ds>>>(h, next, l + 1 < L ? xn : fn);
    }
    // every row of the final norm: the head over the draft vocabulary, its top 16, the selector projection
    quant(fn, R, N);
    if (R > MAXR)
        (head_q8 ? mmv_q8_pair : mmv_q6k_pair)(head, nvocab, N, qa, qb, logits, logits + (int64_t)MAXR * nvocab, ds);
    else
        (head_q8 ? mmv_q8 : mmv_q6k)(head, nvocab, N, qa, logits, ds);
    mm(hp, RANK, N, R, hsel);
    static_assert(TOPP * TOPK <= 2048, "k_top16 takes at most 2048 values a block");
    if (nvocab / TOPP > 2048) throw std::runtime_error("drafter: a draft vocabulary part over 2048 tokens");
    k_top16<<<dim3(R, TOPP), 256, 0, ds>>>(logits, nullptr, nvocab / TOPP, nullptr, partv, parti);
    k_top16<<<dim3(R, 1), 256, 0, ds>>>(partv, parti, TOPP * TOPK, vocab, topv, topt);
    k_select<Geo><<<G, 256, 0, ds>>>(hsel, topv, topt, pred, succ, bm, samp, drafts, probs, dq, ct, cq, gd, gp);
    check("draft");
}

template <class Geo>
void Core<Geo>::run(cudaGraphExec_t g, cudaStream_t st, int sl, const float* taps, int n, const int32_t* h_src,
                    cudaEvent_t copied) {
    if (st != ds) {
        ck(cudaEventRecord(in, st), "order");
        ck(cudaStreamWaitEvent(ds, in), "order");
    }
    if (taps != nullptr)
        ck(cudaMemcpyAsync(ctx_in, taps, (size_t)n * NTAP * N * sizeof(float), cudaMemcpyDeviceToDevice, ds), "taps");
    if (sl >= 0)
        ck(cudaMemcpyAsync(meta + 4 * sl, h_src != nullptr ? h_src : h_meta + 4 * sl, 4 * sizeof(int32_t),
                           cudaMemcpyHostToDevice, ds),
           "meta");
    else
        ck(cudaMemcpyAsync(bm, h_bm, 4 * MAXS * sizeof(int32_t), cudaMemcpyHostToDevice, ds), "draft groups");
    if (sl < 0)
        ck(cudaMemcpyAsync(samp, h_samp, 4 * MAXS * sizeof(float), cudaMemcpyHostToDevice, ds), "draft sampling");
    ck(cudaEventRecord(copied != nullptr ? copied : staged, ds), "meta");
    ck(cudaGraphLaunch(g, ds), "launch");
    if (st != ds) {
        ck(cudaEventRecord(out, ds), "order");
        ck(cudaStreamWaitEvent(st, out), "order");
    }
}

template <class Geo>
void Core<Geo>::warm() {
    for (int sl = 0; sl < sessions; ++sl)
        if (Ls[0].rk[sl] != nullptr)
            for (int n = 1; n <= MAXR; ++n) capture(ds, &ctx_graph[sl][n], [&] { record_context(n, sl); });
    for (int G = 1; G <= sessions; ++G) capture(ds, &draft_graph[G], [&] { record_draft(G); });
}

template <class Geo>
void Core<Geo>::context(const float* taps, int n, int pos0, cudaStream_t st, int slot) {
    if (n < 1 || n > MAXR) throw std::runtime_error("drafter: 1 to 16 context rows a call");
    if (slot < 0 || slot >= sessions) throw std::runtime_error("drafter: no such session");
    if (Ls[0].rk[slot] == nullptr) throw std::runtime_error("drafter: the session is closed");
    capture(ds, &ctx_graph[slot][n], [&] { record_context(n, slot); });
    const int k = ring_at++ % kRing;
    ck(cudaEventSynchronize(ring_ev[k]), "staging");
    int32_t* m = h_ring + 4 * k;
    std::memcpy(m, h_meta + 4 * slot, 4 * sizeof(int32_t));
    m[2] = pos0;
    run(ctx_graph[slot][n], st, slot, taps, n, m, ring_ev[k]);
}

template <class Geo>
void Core<Geo>::draft_batch(const int* slots, const int* anchors, const int* s, int G, const DraftSampling* sampling) {
    if (G < 1 || G > MAXS) throw std::runtime_error("drafter: 1 to 4 sessions a draft");
    for (int g = 0; g < G; ++g) {
        if (slots[g] < 0 || slots[g] >= sessions) throw std::runtime_error("drafter: no such session");
        if (Ls[0].rk[slots[g]] == nullptr) throw std::runtime_error("drafter: the session is closed");
        for (int h = 0; h < g; ++h)
            if (slots[h] == slots[g]) throw std::runtime_error("drafter: a session twice in one draft");
    }
    capture(ds, &draft_graph[G], [&] { record_draft(G); });
    ck(cudaEventSynchronize(staged), "staging");
    for (int g = 0; g < G; ++g) {
        h_bm[4 * g] = slots[g];
        h_bm[4 * g + 1] = anchors[g];
        h_bm[4 * g + 2] = s[g];
        const DraftSampling ds = sampling != nullptr ? sampling[g] : DraftSampling{};
        h_bm[4 * g + 3] = (int32_t)(ds.temperature > 0.0f ? ds.seed | 1u : 0u);
        h_samp[4 * g] = ds.temperature, h_samp[4 * g + 1] = ds.top_p, h_samp[4 * g + 2] = (float)ds.top_k;
    }
    run(draft_graph[G], ds, -1);
}

template <class Geo>
void Core<Geo>::read(int32_t* drafts, float* probs, int slot, Q* q) {
    int32_t* h = h_out;
    ck(cudaMemcpyAsync(h, this->drafts + ND * slot, ND * sizeof(int32_t), cudaMemcpyDeviceToHost, ds), "drafts");
    ck(cudaMemcpyAsync(h + ND, this->probs + ND * slot, ND * sizeof(float), cudaMemcpyDeviceToHost, ds), "probs");
    if (q != nullptr) {
        ck(cudaMemcpyAsync(h + 2 * ND, dq + ND * slot, ND * sizeof(float), cudaMemcpyDeviceToHost, ds), "q");
        ck(cudaMemcpyAsync(h + 3 * ND, ct + ND * TOPK * slot, ND * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, ds),
           "candidates");
        ck(cudaMemcpyAsync(h + (3 + TOPK) * ND, cq + ND * TOPK * slot, ND * TOPK * sizeof(float),
                           cudaMemcpyDeviceToHost, ds),
           "candidate q");
        ck(cudaMemcpyAsync(h + (3 + 2 * TOPK) * ND, gd + ND * slot, ND * sizeof(int32_t), cudaMemcpyDeviceToHost, ds),
           "greedy drafts");
        ck(cudaMemcpyAsync(h + (4 + 2 * TOPK) * ND, gp + ND * slot, ND * sizeof(float), cudaMemcpyDeviceToHost, ds),
           "greedy probs");
    }
    ck(cudaStreamSynchronize(ds), "drafts");
    std::memcpy(drafts, h, ND * sizeof(int32_t));
    std::memcpy(probs, h + ND, ND * sizeof(float));
    if (q != nullptr) {
        std::memcpy(q->of, h + 2 * ND, ND * sizeof(float));
        std::memcpy(q->tok, h + 3 * ND, ND * TOPK * sizeof(int32_t));
        std::memcpy(q->q, h + (3 + TOPK) * ND, ND * TOPK * sizeof(float));
        std::memcpy(q->best, h + (3 + 2 * TOPK) * ND, ND * sizeof(int32_t));
        std::memcpy(q->best_p, h + (4 + 2 * TOPK) * ND, ND * sizeof(float));
    }
}

}  // namespace
}  // namespace q4::df2
