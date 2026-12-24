#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <stdexcept>

#include "geo.hpp"
#include "kdev.cuh"
#include "kern.cuh"
#include "mma.cuh"

namespace m5 {

using namespace geo;

namespace {

__device__ float quant128(const float x[4], uint8_t* codes, int lane) {
    float m = 0.f;
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(x[i]));
    m = warp_max(m);
    float s = ue8m0(m), inv = s == 0.f ? 0.f : 1.f / s;
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__global__ void k_attn_store(const float* ax, const float* kn_w, const float* kn_b, AttnCache c, const int* posp) {
    int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, p = *posp + t;
    const float* r = ax + size_t(t) * AXR;
    float x[4];
    if (w < 4) {
        const float* src = r + AQ + w * 128;
        for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
        uint8_t* dst = (w < 2 ? c.k : c.v) + size_t(p) * AD + (w & 1) * 128;
        float s = quant128(x, dst, lane);
        if (lane == 0) (w < 2 ? c.ks : c.vs)[size_t(p) * 2 + (w & 1)] = s;
    } else if (w == 4) {
        const float* src = r + AQ + AKV;
        float m = 0.f;
        for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i], m += x[i];
        m = warp_sum(m) / ID;
        float var = 0.f;
        for (int i = 0; i < 4; ++i) var += (x[i] - m) * (x[i] - m);
        float inv = rsqrtf(warp_sum(var) / ID + IEPS);
        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            x[i] = (x[i] - m) * inv * kn_w[d] + kn_b[d];
        }
        float s = quant128(x, c.ik + size_t(p) * ID, lane);
        if (lane == 0) c.iks[p] = s;
    }
}

__global__ void k_index_query(float* qi, const float* ax, float* wi) {
    int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* q = qi + size_t(t) * IH * ID + h * ID;
    float x[4], m = 0.f;
    for (int i = 0; i < 4; ++i) x[i] = q[lane + 32 * i], m = fmaxf(m, fabsf(x[i]));
    m = warp_max(m);
    float s = ue8m0(m), inv = s == 0.f ? 0.f : 1.f / s;
    for (int i = 0; i < 4; ++i) q[lane + 32 * i] = fp8(to_e4m3(x[i] * inv));
    if (lane == 0) wi[t * IH + h] = ax[size_t(t) * AXR + AQ + AKV + ID + h] * s * rsqrtf(float(IH * ID));
}

constexpr int IS_ROWS = 4;

__global__ void k_index_scores_few(const float* qi, const float* wi, AttnCache c, const int* posp, int T, float* scores,
                                   int sstride) {
    const int t0 = blockIdx.y * IS_ROWS, rows = min(IS_ROWS, T - t0), j = blockIdx.x * blockDim.x + threadIdx.x,
              pos = *posp;
    if (pos + t0 + rows <= TOPK) return;
    __shared__ float q[IS_ROWS][IH][ID], wh[IS_ROWS][IH];
    for (int i = threadIdx.x; i < rows * IH * ID; i += blockDim.x)
        q[i / (IH * ID)][(i / ID) % IH][i % ID] = qi[size_t(t0) * IH * ID + i];
    if (threadIdx.x < rows * IH) wh[threadIdx.x / IH][threadIdx.x % IH] = wi[t0 * IH + threadIdx.x];
    __syncthreads();
    if (j > pos + t0 + rows - 1) return;
    const uint4* kp = reinterpret_cast<const uint4*>(c.ik + size_t(j) * ID);
    float d[IS_ROWS][IH] = {};
    for (int b = 0; b < ID / 16; ++b) {
        const uint4 u = kp[b];
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 lo = fp8x2(uint16_t(w4[e] & 0xffff)), hi = fp8x2(uint16_t(w4[e] >> 16));
            const int i = b * 16 + e * 4;
#pragma unroll
            for (int r = 0; r < IS_ROWS; ++r)
                if (r < rows)
#pragma unroll
                    for (int h = 0; h < IH; ++h)
                        d[r][h] +=
                            q[r][h][i] * lo.x + q[r][h][i + 1] * lo.y + q[r][h][i + 2] * hi.x + q[r][h][i + 3] * hi.y;
        }
    }
    const float ks = c.iks[j];
#pragma unroll
    for (int r = 0; r < IS_ROWS; ++r) {
        const int t = t0 + r;
        if (r >= rows || pos + t + 1 <= TOPK || j > pos + t) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) sc += wh[r][h] * fmaxf(d[r][h], 0.f);
        scores[size_t(t) * sstride + j] = sc * ks;
    }
}

__device__ __forceinline__ uint32_t order_key(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

__global__ void __launch_bounds__(1024) k_topk(const float* scores, int sstride, const int* posp, int* sel) {
    int t = blockIdx.x, n = *posp + t + 1;
    if (n <= TOPK) return;
    const float* sc = scores + size_t(t) * sstride;
    __shared__ int hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_k;
    uint32_t prefix = 0, mask = 0;
    int k = TOPK;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            uint32_t u = order_key(sc[j]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, b = 255;
            for (; b > 0 && acc + hist[b] < k; --b) acc += hist[b];
            s_prefix = prefix | (uint32_t(b) << shift);
            s_k = k - acc;
        }
        __syncthreads();
        prefix = s_prefix, k = s_k, mask |= 255u << shift;
        __syncthreads();
    }
    using Scan = cub::BlockScan<int, 1024>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int carry[2];
    if (threadIdx.x == 0) carry[0] = carry[1] = 0;
    __syncthreads();
    int* out = sel + size_t(t) * TOPK;
    for (int base = 0; base < n; base += 1024) {
        int j = base + threadIdx.x;
        uint32_t u = j < n ? order_key(sc[j]) : 0u;
        int gt = j < n && u > prefix, eq = j < n && u == prefix;
        int packed = gt | (eq << 16), excl, total;
        Scan(tmp).ExclusiveSum(packed, excl, total);
        int gt_before = carry[0] + (excl & 0xffff), eq_before = carry[1] + (excl >> 16);
        if (gt || (eq && eq_before < k)) out[gt_before + min(eq_before, k)] = j;
        __syncthreads();
        if (threadIdx.x == 0) carry[0] += total & 0xffff, carry[1] += total >> 16;
        __syncthreads();
    }
}

struct TopkRow {
    int hist[TOPK_BINS];
    uint32_t prefix, mask;
    int k, pad;
    int cnt[TOPK_BLOCKS][2];
};

__device__ __forceinline__ int topk_n(const int* posp, int t) {
    return *posp + t + 1;
}

__global__ void __launch_bounds__(256)
    k_topk_hist(const float* scores, int sstride, const int* posp, TopkRow* rows, int shift, int bits, int pass) {
    const int t = blockIdx.y, n = topk_n(posp, t);
    if (n <= TOPK) return;
    TopkRow& r = rows[t];
    __shared__ int h[TOPK_BINS];
    for (int i = threadIdx.x; i < TOPK_BINS; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const uint32_t prefix = pass ? r.prefix : 0u, mask = pass ? r.mask : 0u, m = (1u << bits) - 1;
    const int chunk = (n + TOPK_BLOCKS - 1) / TOPK_BLOCKS, j0 = blockIdx.x * chunk, j1 = min(n, j0 + chunk);
    const float* sc = scores + size_t(t) * sstride;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
        const uint32_t u = order_key(sc[j]);
        if ((u & mask) == prefix) atomicAdd(&h[(u >> shift) & m], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i <= int(m); i += blockDim.x)
        if (h[i]) atomicAdd(&r.hist[i], h[i]);
}

__global__ void __launch_bounds__(1024) k_topk_pick(const int* posp, TopkRow* rows, int shift, int bits, int pass) {
    const int t = blockIdx.x, n = topk_n(posp, t);
    if (n <= TOPK) return;
    TopkRow& r = rows[t];
    const int k = pass ? r.k : TOPK, bins = 1 << bits;
    int c[2], incl[2];
    for (int e = 0; e < 2; ++e) {
        const int b = bins - 1 - (2 * threadIdx.x + e);
        c[e] = b >= 0 ? r.hist[b] : 0;
    }
    using Scan = cub::BlockScan<int, 1024>;
    __shared__ typename Scan::TempStorage tmp;
    Scan(tmp).InclusiveSum(c, incl);
    __syncthreads();
    for (int e = 0; e < 2; ++e) {
        const int b = bins - 1 - (2 * threadIdx.x + e), above = incl[e] - c[e];
        if (b >= 0 && above < k && incl[e] >= k) {
            r.prefix = (pass ? r.prefix : 0u) | (uint32_t(b) << shift);
            r.mask = (pass ? r.mask : 0u) | (uint32_t(bins - 1) << shift);
            r.k = k - above;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < bins; i += blockDim.x) r.hist[i] = 0;
}

__global__ void __launch_bounds__(256) k_topk_count(const float* scores, int sstride, const int* posp, TopkRow* rows) {
    const int t = blockIdx.y, n = topk_n(posp, t);
    if (n <= TOPK) return;
    TopkRow& r = rows[t];
    const uint32_t thr = r.prefix;
    const int chunk = (n + TOPK_BLOCKS - 1) / TOPK_BLOCKS, j0 = blockIdx.x * chunk, j1 = min(n, j0 + chunk);
    const float* sc = scores + size_t(t) * sstride;
    int gt = 0, eq = 0;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
        const uint32_t u = order_key(sc[j]);
        gt += u > thr, eq += u == thr;
    }
    using Reduce = cub::BlockReduce<int, 256>;
    __shared__ typename Reduce::TempStorage tmp;
    gt = Reduce(tmp).Sum(gt);
    __syncthreads();
    eq = Reduce(tmp).Sum(eq);
    if (threadIdx.x == 0) r.cnt[blockIdx.x][0] = gt, r.cnt[blockIdx.x][1] = eq;
}

__global__ void __launch_bounds__(256)
    k_topk_write(const float* scores, int sstride, const int* posp, const TopkRow* rows, int* sel) {
    const int t = blockIdx.y, n = topk_n(posp, t);
    if (n <= TOPK) return;
    const TopkRow& r = rows[t];
    const uint32_t thr = r.prefix;
    const int k = r.k, chunk = (n + TOPK_BLOCKS - 1) / TOPK_BLOCKS, j0 = blockIdx.x * chunk, j1 = min(n, j0 + chunk);
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int carry[2];
    if (threadIdx.x == 0) {
        int gt = 0, eq = 0;
        for (int b = 0; b < blockIdx.x; ++b) gt += r.cnt[b][0], eq += r.cnt[b][1];
        carry[0] = gt, carry[1] = eq;
    }
    __syncthreads();
    if (carry[1] >= k && r.cnt[blockIdx.x][0] == 0) return;
    const float* sc = scores + size_t(t) * sstride;
    int* out = sel + size_t(t) * TOPK;
    for (int base = j0; base < j1; base += 256) {
        const int j = base + threadIdx.x;
        const uint32_t u = j < j1 ? order_key(sc[j]) : 0u;
        const int gt = j < j1 && u > thr, eq = j < j1 && u == thr, packed = gt | (eq << 16);
        int excl, total;
        Scan(tmp).ExclusiveSum(packed, excl, total);
        const int gt_before = carry[0] + (excl & 0xffff), eq_before = carry[1] + (excl >> 16);
        if (gt || (eq && eq_before < k)) out[gt_before + min(eq_before, k)] = j;
        __syncthreads();
        if (threadIdx.x == 0) carry[0] += total & 0xffff, carry[1] += total >> 16;
        __syncthreads();
    }
}

constexpr int AT_NK = 64, AT_KS = AD + 8, AT_PS = AT_NK + 8, AT_SS = AT_NK + 4;
constexpr int AT_SMEM =
    (2 * AH * AT_KS + 2 * AT_NK * AT_KS + 4 * AH * AT_PS) * 2 + (AH * AT_SS + 4 * AT_NK + 3 * AH) * 4 + AT_NK * 4;

__device__ __forceinline__ void fp8x16_bf16(const uint4& u, __nv_bfloat16* dst) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    uint32_t r[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = fp8x2(uint16_t(w[i] & 0xffff)), b = fp8x2(uint16_t(w[i] >> 16));
        r[2 * i] = pack(a.x, a.y), r[2 * i + 1] = pack(b.x, b.y);
    }
    reinterpret_cast<uint4*>(dst)[0] = make_uint4(r[0], r[1], r[2], r[3]);
    reinterpret_cast<uint4*>(dst)[1] = make_uint4(r[4], r[5], r[6], r[7]);
}

// q and the probabilities enter the BF16 tensor cores as two planes (rounding and rest) to keep fp32 accuracy; E4M3
// keys and values convert to BF16 exactly.
constexpr int IX_Q = 16, IX_K = 64, IX_S = ID + 8, IX_BLOCKS = 256;

__device__ __forceinline__ void index_score_out(float* scores, int sstride, const AttnCache& c, int pos, int t, int j,
                                                float v0, float v1) {
    if (pos + t + 1 <= TOPK) return;
    float* row = scores + size_t(t) * sstride;
    if (j <= pos + t) row[j] = v0 * c.iks[j];
    if (j + 1 <= pos + t) row[j + 1] = v1 * c.iks[j + 1];
}

__global__ void __launch_bounds__(256)
    k_index_scores_mma(const float* qi, const float* wi, AttnCache c, const int* posp, int T, int stages, float* scores,
                       int sstride) {
    const int t0 = blockIdx.y * IX_Q, rows = min(IX_Q, T - t0), pos = *posp, tid = threadIdx.x, w = tid >> 5,
              lane = tid & 31;
    if (pos + t0 + rows <= TOPK) return;
    const int last = pos + t0 + rows - 1;
    __shared__ __align__(16) __nv_bfloat16 qs[IX_Q * IH][IX_S], ks[IX_K][IX_S];
    __shared__ float wh[IX_Q][IH];
    for (int i = tid; i < IX_Q * IH * ID; i += blockDim.x)
        qs[i / ID][i % ID] = __float2bfloat16_rn(i / (IH * ID) < rows ? qi[size_t(t0) * IH * ID + i] : 0.f);
    if (tid < IX_Q * IH) wh[tid / IH][tid % IH] = tid / IH < rows ? wi[t0 * IH + tid] : 0.f;
    const int mtiles = (rows + 3) / 4, g = lane >> 2, h = g & 3;
    for (int s = blockIdx.x; s < stages && s * IX_K <= last; s += gridDim.x) {
        const int k0 = s * IX_K;
        __syncthreads();
        for (int i = tid; i < IX_K * (ID / 16); i += blockDim.x) {
            const int r = i / (ID / 16), part = i % (ID / 16), j = k0 + r;
            const uint4 u = j <= last ? *reinterpret_cast<const uint4*>(c.ik + size_t(j) * ID + part * 16) : uint4{};
            fp8x16_bf16(u, &ks[r][part * 16]);
        }
        __syncthreads();
        for (int item = w; item < mtiles * (IX_K / 16); item += blockDim.x / 32) {
            const int mt = item % mtiles, np = item / mtiles;
            float acc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < ID / 16; ++kk) {
                uint32_t a[4], b[4];
                ldsm4(a, &qs[mt * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8]);
                ldsm4(b, &ks[np * 16 + (lane & 7) + (lane >> 4) * 8][kk * 16 + ((lane >> 3) & 1) * 8]);
                const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
                mma_bf16(acc[0], a, b0);
                mma_bf16(acc[1], a, b1);
            }
            const int qa = mt * 4 + (g >> 2), qb = qa + 2;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float v[4] = {wh[qa][h] * fmaxf(acc[nt][0], 0.f), wh[qa][h] * fmaxf(acc[nt][1], 0.f),
                              wh[qb][h] * fmaxf(acc[nt][2], 0.f), wh[qb][h] * fmaxf(acc[nt][3], 0.f)};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    v[e] += __shfl_xor_sync(~0u, v[e], 4);
                    v[e] += __shfl_xor_sync(~0u, v[e], 8);
                }
                if (h != 0) continue;
                const int j = k0 + np * 16 + nt * 8 + 2 * (lane & 3);
                if (qa < rows) index_score_out(scores, sstride, c, pos, t0 + qa, j, v[0], v[1]);
                if (qb < rows) index_score_out(scores, sstride, c, pos, t0 + qb, j, v[2], v[3]);
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_attn(const float* ax, AttnCache c, const int* sel, const int* posp, float* o) {
    const int t = blockIdx.x, p = *posp + t, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2,
              t4 = lane & 3;
    const int n = min(p + 1, TOPK);
    const bool all = p + 1 <= TOPK;
    extern __shared__ __align__(16) uint8_t sm[];
    __nv_bfloat16* Qs = reinterpret_cast<__nv_bfloat16*>(sm);
    __nv_bfloat16* Ks = Qs + 2 * AH * AT_KS;
    __nv_bfloat16* Vs = Ks + AT_NK * AT_KS;
    __nv_bfloat16* Ps = Vs + AT_NK * AT_KS;
    float* Ss = reinterpret_cast<float*>(Ps + 4 * AH * AT_PS);
    float* ksc = Ss + AH * AT_SS;
    float* vsc = ksc + 2 * AT_NK;
    float* rowm = vsc + 2 * AT_NK;
    float* rowl = rowm + AH;
    float* alpha = rowl + AH;
    int* keys = reinterpret_cast<int*>(alpha + AH);
    const float* q = ax + size_t(t) * AXR;
    for (int i = tid; i < AH * AD; i += 128) {
        const float x = q[(i / AD) * AD + i % AD];
        const __nv_bfloat16 hi = __float2bfloat16_rn(x);
        Qs[(i / AD) * AT_KS + i % AD] = hi;
        Qs[(AH + i / AD) * AT_KS + i % AD] = __float2bfloat16_rn(x - __bfloat162float(hi));
    }
    if (tid < AH) rowm[tid] = -INFINITY, rowl[tid] = 0.f;
    float acc[8][4] = {};
    const int half = w >> 1;
    for (int k0 = 0; k0 < n; k0 += AT_NK) {
        const int nk = min(AT_NK, n - k0);
        __syncthreads();
        if (tid < AT_NK) {
            const int j = tid < nk ? (all ? k0 + tid : sel[size_t(t) * TOPK + k0 + tid]) : -1;
            keys[tid] = j;
            ksc[2 * tid] = j >= 0 ? c.ks[size_t(j) * 2] : 0.f,
                    ksc[2 * tid + 1] = j >= 0 ? c.ks[size_t(j) * 2 + 1] : 0.f;
            vsc[2 * tid] = j >= 0 ? c.vs[size_t(j) * 2] : 0.f,
                    vsc[2 * tid + 1] = j >= 0 ? c.vs[size_t(j) * 2 + 1] : 0.f;
        }
        __syncthreads();
        for (int i = tid; i < AT_NK * (AD / 16); i += 128) {
            const int s = i / (AD / 16), part = i % (AD / 16), j = keys[s];
            const uint4 kk = j >= 0 ? *reinterpret_cast<const uint4*>(c.k + size_t(j) * AD + part * 16) : uint4{};
            const uint4 vv = j >= 0 ? *reinterpret_cast<const uint4*>(c.v + size_t(j) * AD + part * 16) : uint4{};
            fp8x16_bf16(kk, Ks + s * AT_KS + part * 16);
            fp8x16_bf16(vv, Vs + s * AT_KS + part * 16);
        }
        __syncthreads();
        {
            float sc[2][2][4] = {};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int d0 = hf * 128 + ks * 16;
                    uint32_t ah[4], al[4], b[4];
                    ldsm4(ah, Qs + (lane & 15) * AT_KS + d0 + (lane >> 4) * 8);
                    ldsm4(al, Qs + (AH + (lane & 15)) * AT_KS + d0 + (lane >> 4) * 8);
                    ldsm4(b, Ks + (w * 16 + (lane & 7) + (lane >> 4) * 8) * AT_KS + d0 + ((lane >> 3) & 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const uint32_t bb[2] = {b[2 * nt], b[2 * nt + 1]};
                        mma_bf16(sc[hf][nt], ah, bb);
                        mma_bf16(sc[hf][nt], al, bb);
                    }
                }
            const float scale = rsqrtf(float(AD));
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = w * 16 + nt * 8 + 2 * t4 + (r & 1), row = g + (r >> 1) * 8;
                    Ss[row * AT_SS + col] =
                        col < nk ? (sc[0][nt][r] * ksc[2 * col] + sc[1][nt][r] * ksc[2 * col + 1]) * scale : -INFINITY;
                }
        }
        __syncthreads();
        {
            const int row = tid >> 3, seg = (tid & 7) * 8;
            float x[8], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = Ss[row * AT_SS + seg + i], mx = fmaxf(mx, x[i]);
#pragma unroll
            for (int m = 1; m < 8; m <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
            const float mold = rowm[row], mnew = fmaxf(mold, mx);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = __expf(x[i] - mnew);
                sum += e;
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const float pv = e * vsc[2 * (seg + i) + hf];
                    const __nv_bfloat16 hi = __float2bfloat16_rn(pv);
                    Ps[((hf * 2) * AH + row) * AT_PS + seg + i] = hi;
                    Ps[((hf * 2 + 1) * AH + row) * AT_PS + seg + i] = __float2bfloat16_rn(pv - __bfloat162float(hi));
                }
            }
#pragma unroll
            for (int m = 1; m < 8; m <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
            if ((tid & 7) == 0) {
                const float a = __expf(mold - mnew);
                alpha[row] = a, rowl[row] = rowl[row] * a + sum, rowm[row] = mnew;
            }
        }
        __syncthreads();
        const float a0 = alpha[g], a1 = alpha[g + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) acc[nt][0] *= a0, acc[nt][1] *= a0, acc[nt][2] *= a1, acc[nt][3] *= a1;
#pragma unroll
        for (int ks = 0; ks < AT_NK / 16; ++ks) {
            uint32_t ph[4], pl[4];
            ldsm4(ph, Ps + ((half * 2) * AH + (lane & 15)) * AT_PS + ks * 16 + (lane >> 4) * 8);
            ldsm4(pl, Ps + ((half * 2 + 1) * AH + (lane & 15)) * AT_PS + ks * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                ldsm4t(b, Vs + (ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * AT_KS + w * 64 + np * 16 +
                              (lane >> 4) * 8);
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const uint32_t bb[2] = {b[2 * h2], b[2 * h2 + 1]};
                    mma_bf16(acc[np * 2 + h2], ph, bb);
                    mma_bf16(acc[np * 2 + h2], pl, bb);
                }
            }
        }
    }
    __syncthreads();
    const float l0 = 1.f / rowl[g], l1 = 1.f / rowl[g + 8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = w * 64 + nt * 8 + 2 * t4;
        float* o0 = o + size_t(t) * AQ + g * AD + d;
        float* o1 = o + size_t(t) * AQ + (g + 8) * AD + d;
        *reinterpret_cast<float2*>(o0) = make_float2(acc[nt][0] * l0, acc[nt][1] * l0);
        *reinterpret_cast<float2*>(o1) = make_float2(acc[nt][2] * l1, acc[nt][3] * l1);
    }
}

__global__ void __launch_bounds__(256)
    k_attn_part(const float* ax, AttnCache c, const int* sel, const int* posp, float* part) {
    constexpr int PER = TOPK / ATTN_S;
    const int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, p = *posp + t, tid = threadIdx.x, w = tid >> 5,
              lane = tid & 31;
    const int n = min(p + 1, TOPK), s0 = sp * PER, cnt = min(n, s0 + PER) - s0;
    const bool all = p + 1 <= TOPK;
    float* out = part + (size_t(t * AH + h) * ATTN_S + sp) * (AD + 2);
    if (cnt <= 0) {
        if (tid == 0) out[0] = -FLT_MAX, out[1] = 0.f;
        out[2 + tid] = 0.f;
        return;
    }
    __shared__ float sc[PER];
    __shared__ int key[PER];
    const float* q = ax + size_t(t) * AXR + h * AD;
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = q[lane * 8 + i];
    for (int s = tid; s < cnt; s += blockDim.x) key[s] = all ? s0 + s : sel[size_t(t) * TOPK + s0 + s];
    __syncthreads();
    const float scale = rsqrtf(float(AD));
    for (int s = w; s < cnt; s += 8) {
        const int j = key[s];
        uint2 u = *reinterpret_cast<const uint2*>(c.k + size_t(j) * AD + lane * 8);
        float ks = c.ks[size_t(j) * 2 + (lane >> 4)];
        float2 a = fp8x2(uint16_t(u.x & 0xffff)), b = fp8x2(uint16_t(u.x >> 16));
        float2 cc = fp8x2(uint16_t(u.y & 0xffff)), d = fp8x2(uint16_t(u.y >> 16));
        float dot = qv[0] * a.x + qv[1] * a.y + qv[2] * b.x + qv[3] * b.y + qv[4] * cc.x + qv[5] * cc.y + qv[6] * d.x +
                    qv[7] * d.y;
        dot = warp_sum(dot * ks);  // each 128-value half of a key carries its own scale
        if (lane == 0) sc[s] = dot * scale;
    }
    __syncthreads();
    float m = -FLT_MAX;
    for (int s = tid; s < cnt; s += blockDim.x) m = fmaxf(m, sc[s]);
    __shared__ float mx[8];
    m = warp_max(m);
    if (lane == 0) mx[w] = m;
    __syncthreads();
    m = mx[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, mx[i]);
    float z = 0.f;
    for (int s = tid; s < cnt; s += blockDim.x) {
        const float e = __expf(sc[s] - m);
        sc[s] = e;
        z += e;
    }
    z = block_sum(z);
    __syncthreads();
    float acc = 0.f;
    const int half = tid >> 7;
    for (int s = 0; s < cnt; ++s) {
        const int j = key[s];
        acc += sc[s] * fp8(c.v[size_t(j) * AD + tid]) * c.vs[size_t(j) * 2 + half];
    }
    out[2 + tid] = acc;
    if (tid == 0) out[0] = m, out[1] = z;
}

__global__ void __launch_bounds__(256) k_attn_join(const float* part, float* o) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* pp = part + size_t(t * AH + h) * ATTN_S * (AD + 2);
    float m = -FLT_MAX;
    for (int sp = 0; sp < ATTN_S; ++sp) m = fmaxf(m, pp[sp * (AD + 2)]);
    float z = 0.f, acc = 0.f;
    for (int sp = 0; sp < ATTN_S; ++sp) {
        const float zs = pp[sp * (AD + 2) + 1];
        if (zs == 0.f) continue;
        const float f = __expf(pp[sp * (AD + 2)] - m);
        z += zs * f;
        acc += pp[sp * (AD + 2) + 2 + tid] * f;
    }
    o[size_t(t) * AQ + h * AD + tid] = acc / z;
}

}  // namespace

void attn_store(const float* ax, const float* kn_w, const float* kn_b, AttnCache c, const int* posp, int pos_max, int T,
                cudaStream_t st) {
    if (pos_max + T > c.cap) throw std::runtime_error("attention cache full");
    k_attn_store<<<T, 256, 0, st>>>(ax, kn_w, kn_b, c, posp);
}
void index_query(float* qi, const float* ax, float* wi, int T, cudaStream_t st) {
    k_index_query<<<T, IH * 32, 0, st>>>(qi, ax, wi);
}
void index_scores(const float* qi, const float* wi, AttnCache c, const int* posp, int pos_max, int T, float* scores,
                  int sstride, cudaStream_t st) {
    if (T <= IS_ROWS) {
        k_index_scores_few<<<dim3(blocks(pos_max + T, 256), 1), 256, 0, st>>>(qi, wi, c, posp, T, scores, sstride);
        return;
    }
    const int stages = (pos_max + T + IX_K - 1) / IX_K;
    k_index_scores_mma<<<dim3(std::min(stages, IX_BLOCKS), (T + IX_Q - 1) / IX_Q), 256, 0, st>>>(
        qi, wi, c, posp, T, stages, scores, sstride);
}
void topk(const float* scores, int sstride, const int* posp, int T, int* sel, int* work, cudaStream_t st) {
    if (T > TOPK_MANY) {
        k_topk<<<T, 1024, 0, st>>>(scores, sstride, posp, sel);
        return;
    }
    auto* rows = reinterpret_cast<TopkRow*>(work);
    const int shift[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
    for (int p = 0; p < 3; ++p) {
        k_topk_hist<<<dim3(TOPK_BLOCKS, T), 256, 0, st>>>(scores, sstride, posp, rows, shift[p], bits[p], p);
        k_topk_pick<<<T, 1024, 0, st>>>(posp, rows, shift[p], bits[p], p);
    }
    k_topk_count<<<dim3(TOPK_BLOCKS, T), 256, 0, st>>>(scores, sstride, posp, rows);
    k_topk_write<<<dim3(TOPK_BLOCKS, T), 256, 0, st>>>(scores, sstride, posp, rows, sel);
}
void attn(const float* ax, AttnCache c, const int* sel, const int* posp, int T, float* o, float* part,
          cudaStream_t st) {
    if (T <= ATTN_SPLIT_T) {
        k_attn_part<<<dim3(AH, T, ATTN_S), 256, 0, st>>>(ax, c, sel, posp, part);
        k_attn_join<<<dim3(AH, T), 256, 0, st>>>(part, o);
        return;
    }
    static const bool smem_set = [] {
        cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM);
        return true;
    }();
    (void)smem_set;
    k_attn<<<T, 128, AT_SMEM, st>>>(ax, c, sel, posp, o);
}

}  // namespace m5
