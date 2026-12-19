#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mma.cuh"
#include "mmh.cuh"
#include "mmq.cuh"
#include "mq5.cuh"

namespace q4 {
namespace {

constexpr int kBlock = 176, kTile = 1408;

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mq5 ") + w + ": " + cudaGetErrorString(e));
}

// Tiled Q5_K, per (8-row tile, super-block): 1 KB of 4-bit codes (lane (n, c), one word per 32-block: byte j holds
// k = 4c+j low and 4c+16+j high), 256 B of fifth bits (one byte per 32-block: bits 0-3 for 4c+j, 4-7 for 4c+16+j),
// then the 8 rows' 16-byte headers (d, dmin, 12 bytes of scales). 1408 B = 8 x 176.
__global__ void k_tile_q5k(const uint8_t* __restrict__ src, int64_t n_out, int nsb, uint8_t* __restrict__ dst) {
    const int64_t tile = blockIdx.x;
    const int sb = blockIdx.y, lane = threadIdx.x, n = lane >> 2, c = lane & 3;
    const int64_t row = tile * 8 + n;
    const uint8_t* s = src + ((uint64_t)row * nsb + sb) * kBlock;
    uint8_t* t = dst + ((uint64_t)tile * nsb + sb) * kTile;
    uint32_t w[8] = {}, hb[8] = {};
    if (row < n_out) {
        const uint8_t* qh = s + 16;
        const uint8_t* qs = s + 48;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int c64 = ib >> 1, half = ib & 1;
            for (int j = 0; j < 4; ++j) {
                const int l0 = 4 * c + j, l1 = 4 * c + 16 + j;
                const uint32_t n0 = (qs[32 * c64 + l0] >> (4 * half)) & 0xF,
                               n1 = (qs[32 * c64 + l1] >> (4 * half)) & 0xF;
                const uint32_t h0 = (qh[l0] >> (2 * c64 + half)) & 1, h1 = (qh[l1] >> (2 * c64 + half)) & 1;
                w[ib] |= (n0 | (n1 << 4)) << (8 * j);
                hb[ib] |= (h0 << j) | (h1 << (4 + j));
            }
        }
    }
    uint4* q = reinterpret_cast<uint4*>(t + 32 * lane);
    q[0] = make_uint4(w[0], w[1], w[2], w[3]);
    q[1] = make_uint4(w[4], w[5], w[6], w[7]);
    *reinterpret_cast<uint2*>(t + 1024 + 8 * lane) = make_uint2(hb[0] | (hb[1] << 8) | (hb[2] << 16) | (hb[3] << 24),
                                                                hb[4] | (hb[5] << 8) | (hb[6] << 16) | (hb[7] << 24));
    if (c == 0)
        *reinterpret_cast<uint4*>(t + 1280 + 16 * n) =
            row < n_out ? *reinterpret_cast<const uint4*>(s) : make_uint4(0, 0, 0, 0);
}

template <int NT>
struct Q5Slab {
    uint4 q[NT][2];
    uint2 hb[NT];
    uint4 h[NT][2];  // headers of rows 2c and 2c + 1
};

template <int NT>
__device__ __forceinline__ void load_q5(Q5Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb,
                                        int lane) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const uint8_t* t = W + ((uint64_t)(tile0 + j) * nsb + sb) * kTile;
        s.q[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane));
        s.q[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane) + 1);
        s.hb[j] = __ldg(reinterpret_cast<const uint2*>(t + 1024 + 8 * lane));
        s.h[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 1280 + 32 * (lane & 3)));
        s.h[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 1280 + 32 * (lane & 3)) + 1);
    }
}

__device__ __forceinline__ uint32_t pick(const uint4& v, int i) {
    return (i & 3) == 0 ? v.x : (i & 3) == 1 ? v.y : (i & 3) == 2 ? v.z : v.w;
}

// d * sc and dmin * m of 32-block ib from a row header (bytes 4-15: the 6-bit scale and min codes)
__device__ __forceinline__ void q5_scale(const uint4& h, int ib, float& dsc, float& dm) {
    auto sb = [&](int i) { return (pick(make_uint4(h.y, h.z, h.w, 0u), i >> 2) >> (8 * (i & 3))) & 0xFFu; };
    uint32_t sc, m;
    if (ib < 4) {
        sc = sb(ib) & 63u;
        m = sb(ib + 4) & 63u;
    } else {
        sc = (sb(ib + 4) & 0xFu) | ((sb(ib - 4) >> 6) << 4);
        m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4);
    }
    dsc = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFFu))) * (float)sc;
    dm = __half2float(__ushort_as_half((unsigned short)(h.x >> 16))) * (float)m;
}

__device__ __forceinline__ uint32_t spread4(uint32_t b) {
    return ((b * 0x00204081u) & 0x01010101u) << 4;
}

// HI: tokens 8..15 present (T > 8); without them the second half of the activation fragment is zeros and not read
template <int NT, int KS, bool HI>
__global__ void __launch_bounds__(32 * KS)
    k_mmv_q5k(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint4* __restrict__ frag,
              const float4* __restrict__ scale, int T, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, c = lane & 3;
    const int nsb = K / 256, nkb = K / 32;
    const int64_t tile0 = (int64_t)blockIdx.x * NT;
    float acc[NT][4] = {};
    const int s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
    const uint4* f0p = frag + lane;
    const uint4* f1p = frag + (uint64_t)nkb * 32 + lane;
    const float4* scp = scale + n;
    constexpr int kOnes = 0x01010101;
    Q5Slab<NT> cur, nxt;
    if (s0 < s1) load_q5<NT>(cur, W, tile0, nsb, s0, lane);
    for (int sb = s0; sb < s1; ++sb) {
        if (sb + 1 < s1) load_q5<NT>(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int kb = sb * 8 + ib;
            const uint4 f0 = __ldg(f0p + kb * 32);
            const uint4 f1 = HI ? __ldg(f1p + kb * 32) : make_uint4(0, 0, 0, 0);
            const float4 sc = __ldg(scp + kb * 8);
            const int a[4] = {(int)f0.x, (int)f1.x, (int)f0.y, (int)f1.y};
            const int ar[4] = {(int)f0.z, (int)f1.z, (int)f0.w, (int)f1.w};
            // the sum of each token's activations over this 32-block, for the min term
            int si[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
            int sr[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
            mma_s8(si, a, kOnes, kOnes);
            mma_s8(sr, ar, kOnes, kOnes);
            const float sx0 = (__int_as_float(si[0]) - kMagic) * sc.x + (__int_as_float(sr[0]) - kMagic) * sc.y;
            const float sx1 = (__int_as_float(si[2]) - kMagic) * sc.z + (__int_as_float(sr[2]) - kMagic) * sc.w;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t w = pick(ib < 4 ? cur.q[j][0] : cur.q[j][1], ib);
                const uint32_t hb = ((ib < 4 ? cur.hb[j].x : cur.hb[j].y) >> (8 * (ib & 3))) & 0xFFu;
                const int b0 = (int)((w & 0x0F0F0F0Fu) | spread4(hb & 0xFu));
                const int b1 = (int)(((w >> 4) & 0x0F0F0F0Fu) | spread4(hb >> 4));
                float dA, mA, dB, mB;
                q5_scale(cur.h[j][0], ib, dA, mA);
                q5_scale(cur.h[j][1], ib, dB, mB);
                int ci[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                int cr[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                mma_s8(ci, a, b0, b1);
                mma_s8(cr, ar, b0, b1);
                const float d4[4] = {dA, dB, dA, dB}, m4[4] = {mA, mB, mA, mB}, sx[4] = {sx0, sx0, sx1, sx1};
                const float dx[4] = {sc.x, sc.x, sc.z, sc.z}, dr[4] = {sc.y, sc.y, sc.w, sc.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float vi = __int_as_float(ci[u]) - kMagic, vr = __int_as_float(cr[u]) - kMagic;
                    acc[j][u] = fmaf(d4[u], fmaf(vi, dx[u], vr * dr[u]), fmaf(-m4[u], sx[u], acc[j][u]));
                }
            }
        }
        if (sb + 1 < s1) cur = nxt;
    }
    __shared__ float red[KS][NT * 4][32];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int u = 0; u < 4; ++u) red[warp][j * 4 + u][lane] = acc[j][u];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float v = red[0][j * 4 + u][lane];
            for (int w = 1; w < KS; ++w) v += red[w][j * 4 + u][lane];
            const int t = u < 2 ? n : n + 8;
            const int64_t row = (tile0 + j) * 8 + 2 * c + (u & 1);
            if (t < T && row < n_out) y[(int64_t)t * n_out + row] = v;
        }
}

// Q5_K for the fp16 chunk matmul (mmh.cuh): row lane >> 2's weights d q - m of 32-block ib, its (d, m) from the lane
// holding that row's header
struct HQ5 {
    template <int NT>
    using Slab = Q5Slab<NT>;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        load_q5<NT>(s, W, tile0, nsb, sb, lane);
    }
    static constexpr bool kMin = true;
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const uint32_t w = pick(ib < 4 ? s.q[j][0] : s.q[j][1], ib);
        const uint32_t hb = ((ib < 4 ? s.hb[j].x : s.hb[j].y) >> (8 * (ib & 3))) & 0xFFu;
        hgemm::u8_h2((w & 0x0F0F0F0Fu) | spread4(hb & 0xFu), b[0], b[1]);
        hgemm::u8_h2(((w >> 4) & 0x0F0F0F0Fu) | spread4(hb >> 4), b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        float dA, mA, dB, mB;
        q5_scale(s.h[j][0], ib, dA, mA);
        q5_scale(s.h[j][1], ib, dB, mB);
        return make_float2(dA, dB);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>& s, int j, int ib) {
        float dA, mA, dB, mB;
        q5_scale(s.h[j][0], ib, dA, mA);
        q5_scale(s.h[j][1], ib, dB, mB);
        return make_float2(mA, mB);
    }
};

// Q5_K for the int8 chunk matmul (mmq.cuh): codes 0..31 as int8, d * sc and dmin * m per row
struct Q5I {
    template <int NT>
    using Slab = Q5Slab<NT>;
    static constexpr bool kMin = true;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        load_q5<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static int2 codes8(const Slab<NT>& s, int j, int ib) {
        const uint32_t w = pick(ib < 4 ? s.q[j][0] : s.q[j][1], ib);
        const uint32_t hb = ((ib < 4 ? s.hb[j].x : s.hb[j].y) >> (8 * (ib & 3))) & 0xFFu;
        return make_int2((int)((w & 0x0F0F0F0Fu) | spread4(hb & 0xFu)),
                         (int)(((w >> 4) & 0x0F0F0F0Fu) | spread4(hb >> 4)));
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return HQ5::scale<NT>(s, j, ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>& s, int j, int ib) {
        return HQ5::min<NT>(s, j, ib);
    }
};

}  // namespace

void mmq_q5k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, const float2* sc, int nwin, float* y,
             cudaStream_t st) {
    i8q::launch<Q5I, 8>(W, n_out, K, frag, sc, nwin, y, st, "mmq q5k");
}

void mmh_q5k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, int nwin, float* sums, float* y,
             cudaStream_t st) {
    hgemm::launch<HQ5, 8>(W, n_out, K, frag, nwin, y, st, "mmh q5k", sums);
}

uint64_t tiled_q5k_bytes(int64_t n_out, int K) {
    return (uint64_t)((n_out + 7) / 8) * (K / 256) * kTile;
}

void tile_q5k(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st) {
    if (K % 256 != 0) throw std::runtime_error("tile_q5k: K must be a multiple of 256");
    k_tile_q5k<<<dim3((unsigned)((n_out + 7) / 8), (unsigned)(K / 256)), 32, 0, st>>>(src, n_out, K / 256, dst);
    check("tile");
}

void mmv_q5k(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st) {
    if (n_out % 16 != 0 || K % 256 != 0 || a.K != K || a.T < 1 || a.T > 16)
        throw std::runtime_error("mmv_q5k: bad shape");
    const unsigned grid = (unsigned)(n_out / 16);
    if (a.T > 8)
        k_mmv_q5k<2, 4, true><<<grid, 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, y);
    else
        k_mmv_q5k<2, 4, false><<<grid, 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, y);
    check("q5k");
}

}  // namespace q4
