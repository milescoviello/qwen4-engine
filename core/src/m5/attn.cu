#include <cuda_fp8.h>

#include <cfloat>
#include <cub/block/block_scan.cuh>
#include <stdexcept>

#include "geo.hpp"
#include "kdev.cuh"
#include "kern.cuh"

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

__global__ void k_index_scores(const float* qi, const float* wi, AttnCache c, const int* posp, float* scores,
                               int sstride) {
    int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x, pos = *posp;
    if (pos + t + 1 <= TOPK) return;  // a query with no more keys than it keeps reads them all
    __shared__ float q[IH][ID], wh[IH];
    for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) q[i / ID][i % ID] = qi[size_t(t) * IH * ID + i];
    if (threadIdx.x < IH) wh[threadIdx.x] = wi[t * IH + threadIdx.x];
    __syncthreads();
    if (j > pos + t) return;
    const uint4* kp = reinterpret_cast<const uint4*>(c.ik + size_t(j) * ID);
    float d[IH] = {};
    for (int b = 0; b < ID / 16; ++b) {
        uint4 u = kp[b];
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
        for (int e = 0; e < 4; ++e) {
            float2 lo = fp8x2(uint16_t(w4[e] & 0xffff)), hi = fp8x2(uint16_t(w4[e] >> 16));
            int i = b * 16 + e * 4;
            for (int h = 0; h < IH; ++h)
                d[h] += q[h][i] * lo.x + q[h][i + 1] * lo.y + q[h][i + 2] * hi.x + q[h][i + 3] * hi.y;
        }
    }
    float sc = 0.f;
    for (int h = 0; h < IH; ++h) sc += wh[h] * fmaxf(d[h], 0.f);
    scores[size_t(t) * sstride + j] = sc * c.iks[j];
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

__global__ void __launch_bounds__(256) k_attn(const float* ax, AttnCache c, const int* sel, const int* posp, float* o) {
    int h = blockIdx.x, t = blockIdx.y, p = *posp + t, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int n = min(p + 1, TOPK);
    bool all = p + 1 <= TOPK;
    __shared__ float sc[TOPK];
    __shared__ int key[TOPK];
    const float* q = ax + size_t(t) * AXR + h * AD;
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = q[lane * 8 + i];
    for (int s = tid; s < n; s += blockDim.x) key[s] = all ? s : sel[size_t(t) * TOPK + s];
    __syncthreads();
    const float scale = rsqrtf(float(AD));
    for (int s = w; s < n; s += 8) {
        int j = key[s];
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
    for (int s = tid; s < n; s += blockDim.x) m = fmaxf(m, sc[s]);
    __shared__ float part[8];
    m = warp_max(m);
    if (lane == 0) part[w] = m;
    __syncthreads();
    m = part[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, part[i]);
    float z = 0.f;
    for (int s = tid; s < n; s += blockDim.x) {
        float e = __expf(sc[s] - m);
        sc[s] = e;
        z += e;
    }
    z = block_sum(z);
    __syncthreads();
    float acc = 0.f;
    int half = tid >> 7;
    for (int s = 0; s < n; ++s) {
        int j = key[s];
        acc += sc[s] * fp8(c.v[size_t(j) * AD + tid]) * c.vs[size_t(j) * 2 + half];
    }
    o[size_t(t) * AQ + h * AD + tid] = acc / z;
}

// decoding's attention (up to ATTN_SPLIT_T query tokens): each head's selected keys in ATTN_S splits, a block a split
// (8 times the blocks, a serial value sum an eighth as long), each writing its max, sum and value sums, then joined
__global__ void __launch_bounds__(256)
    k_attn_part(const float* ax, AttnCache c, const int* sel, const int* posp, float* part) {
    constexpr int PER = TOPK / ATTN_S;
    const int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, p = *posp + t, tid = threadIdx.x, w = tid >> 5,
              lane = tid & 31;
    const int n = min(p + 1, TOPK), s0 = sp * PER, cnt = min(n, s0 + PER) - s0;
    const bool all = p + 1 <= TOPK;
    float* out = part + (size_t(t * AH + h) * ATTN_S + sp) * (AD + 2);
    if (cnt <= 0) {  // no keys in this split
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
    k_index_scores<<<dim3(blocks(pos_max + T, 256), T), 256, 0, st>>>(qi, wi, c, posp, scores, sstride);
}
void topk(const float* scores, int sstride, const int* posp, int T, int* sel, cudaStream_t st) {
    k_topk<<<T, 1024, 0, st>>>(scores, sstride, posp, sel);
}
void attn(const float* ax, AttnCache c, const int* sel, const int* posp, int T, float* o, float* part,
          cudaStream_t st) {
    if (T <= ATTN_SPLIT_T) {
        k_attn_part<<<dim3(AH, T, ATTN_S), 256, 0, st>>>(ax, c, sel, posp, part);
        k_attn_join<<<dim3(AH, T), 256, 0, st>>>(part, o);
        return;
    }
    k_attn<<<dim3(AH, T), 256, 0, st>>>(ax, c, sel, posp, o);
}

}  // namespace m5
