#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mma.cuh"
#include "mmh.cuh"
#include "mmq.cuh"
#include "mq6.cuh"

namespace q4 {
namespace {

constexpr int kBlock = 210, kTile = 1680;

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mq6 ") + w + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t q6_value(const uint8_t* b, int j) {
    const int n = j / 128, w = j % 128, quarter = w / 32, l = w % 32;
    const uint8_t* ql = b + 64 * n;
    const uint8_t* qh = b + 128 + 32 * n;
    const uint32_t lo = quarter == 0   ? ql[l] & 0xF
                        : quarter == 1 ? ql[l + 32] & 0xF
                        : quarter == 2 ? ql[l] >> 4
                                       : ql[l + 32] >> 4;
    return lo | (((qh[l] >> (2 * quarter)) & 3u) << 4);
}

// Tiled Q6_K, per (8-row tile, super-block): 1 KB of low 4 bits (lane (n, c), one word per 32-block: byte j holds
// k = 4c+j low and 16+4c+j high), 512 B of high 2 bits (one word per two 32-blocks: byte j bits 0-1 / 2-3 for the
// even block's k = 4c+j / 16+4c+j, 4-7 the same for the odd block), 128 B of int8 scales, 16 B of d. 8 x 210 B.
__global__ void k_tile_q6k(const uint8_t* __restrict__ src, int64_t n_out, int nsb, uint8_t* __restrict__ dst) {
    const int64_t tile = blockIdx.x;
    const int sb = blockIdx.y, lane = threadIdx.x, n = lane >> 2, c = lane & 3;
    const int64_t row = tile * 8 + n;
    const uint8_t* s = src + ((uint64_t)row * nsb + sb) * kBlock;
    uint8_t* t = dst + ((uint64_t)tile * nsb + sb) * kTile;
    uint32_t lo[8] = {}, hi[4] = {};
    if (row < n_out) {
        for (int kb = 0; kb < 8; ++kb)
            for (int j = 0; j < 4; ++j) {
                const uint32_t a = q6_value(s, 32 * kb + 4 * c + j), b = q6_value(s, 32 * kb + 16 + 4 * c + j);
                lo[kb] |= ((a & 0xF) | ((b & 0xF) << 4)) << (8 * j);
                hi[kb >> 1] |= ((a >> 4) | ((b >> 4) << 2)) << (8 * j + 4 * (kb & 1));
            }
    }
    uint4* q = reinterpret_cast<uint4*>(t + 32 * lane);
    q[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    q[1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
    *reinterpret_cast<uint4*>(t + 1024 + 16 * lane) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    if (c == 0) {
        for (int i = 0; i < 16; ++i) t[1536 + 16 * n + i] = row < n_out ? s[192 + i] : 0;  // 210-byte blocks: 2-aligned
        *reinterpret_cast<uint16_t*>(t + 1664 + 2 * n) = row < n_out ? *reinterpret_cast<const uint16_t*>(s + 208) : 0;
    }
}

__device__ __forceinline__ void mma16_s8(int (&c)[4], int a0, int a1, int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

template <int NT>
struct Q6Slab {
    uint4 lo[NT][2];
    uint4 hi[NT];
    uint4 sc[NT][2];  // int8 scales of rows 2c and 2c + 1
    uint32_t d[NT];   // their d, fp16 pair
};

template <int NT>
__device__ __forceinline__ void load_q6(Q6Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb,
                                        int lane) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const uint8_t* t = W + ((uint64_t)(tile0 + j) * nsb + sb) * kTile;
        s.lo[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane));
        s.lo[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane) + 1);
        s.hi[j] = __ldg(reinterpret_cast<const uint4*>(t + 1024 + 16 * lane));
        s.sc[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 1536 + 32 * (lane & 3)));
        s.sc[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 1536 + 32 * (lane & 3)) + 1);
        s.d[j] = __ldg(reinterpret_cast<const uint32_t*>(t + 1664 + 4 * (lane & 3)));
    }
}

__device__ __forceinline__ uint32_t pick(const uint4& v, int i) {
    return (i & 3) == 0 ? v.x : (i & 3) == 1 ? v.y : (i & 3) == 2 ? v.z : v.w;
}

__device__ __forceinline__ float sc8(const uint4& v, int g) {
    return (float)(int8_t)((pick(v, g >> 2) >> (8 * (g & 3))) & 0xFF);
}

// HI: tokens 8..15 present (T > 8); without them the second half of the activation fragment is zeros and not read
// one warp's sums for tiles [tile0, tile0 + NT) over super-blocks [s0, s1) against a window's int8 activations
template <int NT, bool HI>
__device__ __forceinline__ void q6_sums(const uint8_t* __restrict__ W, int64_t tile0, int nsb, int s0, int s1,
                                        const uint4* __restrict__ frag, const float4* __restrict__ scale, int nkb,
                                        int lane, float (&acc)[NT][4]) {
    const int n = lane >> 2;
    const uint4* f0p = frag + lane;
    const uint4* f1p = frag + (uint64_t)nkb * 32 + lane;
    const float4* scp = scale + n;
    constexpr int kOnes = 0x01010101;
    Q6Slab<NT> cur, nxt;
    if (s0 < s1) load_q6<NT>(cur, W, tile0, nsb, s0, lane);
    for (int sb = s0; sb < s1; ++sb) {
        if (sb + 1 < s1) load_q6<NT>(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int kb = sb * 8 + ib;
            const uint4 f0 = __ldg(f0p + kb * 32), f1 = HI ? __ldg(f1p + kb * 32) : make_uint4(0, 0, 0, 0);
            const float4 sc = __ldg(scp + kb * 8);
            // per token, the activation sums of the two 16-value groups (for the -32 offset)
            float sx[2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int si[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                int sr[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                mma16_s8(si, (int)(h ? f0.y : f0.x), (int)(h ? f1.y : f1.x), kOnes);
                mma16_s8(sr, (int)(h ? f0.w : f0.z), (int)(h ? f1.w : f1.z), kOnes);
                sx[h][0] = (__int_as_float(si[0]) - kMagic) * sc.x + (__int_as_float(sr[0]) - kMagic) * sc.y;
                sx[h][1] = (__int_as_float(si[2]) - kMagic) * sc.z + (__int_as_float(sr[2]) - kMagic) * sc.w;
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t w = pick(ib < 4 ? cur.lo[j][0] : cur.lo[j][1], ib);
                const uint32_t hw = pick(cur.hi[j], ib >> 1) >> (4 * (ib & 1));
                const int bq[2] = {(int)((w & 0x0F0F0F0Fu) | ((hw & 0x03030303u) << 4)),
                                   (int)(((w >> 4) & 0x0F0F0F0Fu) | (((hw >> 2) & 0x03030303u) << 4))};
                const float dA = __half2float(__ushort_as_half((unsigned short)(cur.d[j] & 0xFFFFu)));
                const float dB = __half2float(__ushort_as_half((unsigned short)(cur.d[j] >> 16)));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int ci[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                    int cr[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                    mma16_s8(ci, (int)(h ? f0.y : f0.x), (int)(h ? f1.y : f1.x), bq[h]);
                    mma16_s8(cr, (int)(h ? f0.w : f0.z), (int)(h ? f1.w : f1.z), bq[h]);
                    const int g = 2 * ib + h;
                    const float sAg = dA * sc8(cur.sc[j][0], g), sBg = dB * sc8(cur.sc[j][1], g);
                    const float s4[4] = {sAg, sBg, sAg, sBg}, sxu[4] = {sx[h][0], sx[h][0], sx[h][1], sx[h][1]};
                    const float dx[4] = {sc.x, sc.x, sc.z, sc.z}, dr[4] = {sc.y, sc.y, sc.w, sc.w};
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float vi = __int_as_float(ci[u]) - kMagic, vr = __int_as_float(cr[u]) - kMagic;
                        acc[j][u] = fmaf(s4[u], fmaf(vi, dx[u], fmaf(vr, dr[u], -32.0f * sxu[u])), acc[j][u]);
                    }
                }
            }
        }
        if (sb + 1 < s1) cur = nxt;
    }
}

// the warps' sums (red [KS][2][NT * 4][32]) of windows h < H added in warp order, window h's rows below T[h] to y[h]
template <int NT, int KS, int H>
__device__ __forceinline__ void q6_out(float (&red)[KS][2][NT * 4][32], int64_t tile0, int64_t n_out, const int (&T)[2],
                                       float* const (&y)[2]) {
    const int lane = threadIdx.x & 31, n = lane >> 2, c = lane & 3;
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v = red[0][h][j * 4 + u][lane];
                for (int w = 1; w < KS; ++w) v += red[w][h][j * 4 + u][lane];
                const int t = u < 2 ? n : n + 8;
                const int64_t row = (tile0 + j) * 8 + 2 * c + (u & 1);
                if (t < T[h] && row < n_out) y[h][(int64_t)t * n_out + row] = v;
            }
}

// H windows of activations (a, then b) on the same tiles: the second runs while the tiles are still in cache
template <int NT, int KS, bool HI, int H>
__global__ void __launch_bounds__(32 * KS)
    k_mmv_q6k(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint4* __restrict__ fa,
              const float4* __restrict__ sa, int Ta, const uint4* __restrict__ fb, const float4* __restrict__ sb,
              int Tb, float* __restrict__ ya, float* __restrict__ yb) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nsb = K / 256, nkb = K / 32;
    const int64_t tile0 = (int64_t)blockIdx.x * NT;
    const int s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
    float acc[2][NT][4] = {};
    q6_sums<NT, HI>(W, tile0, nsb, s0, s1, fa, sa, nkb, lane, acc[0]);
    if (H == 2) q6_sums<NT, true>(W, tile0, nsb, s0, s1, fb, sb, nkb, lane, acc[1]);
    __shared__ float red[KS][2][NT * 4][32];
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) red[warp][h][j * 4 + u][lane] = acc[h][j][u];
    __syncthreads();
    if (warp != 0) return;
    const int T[2] = {Ta, Tb};
    float* const y[2] = {ya, yb};
    q6_out<NT, KS, H>(red, tile0, n_out, T, y);
}

// Q6_K for the fp16 chunk matmul (mmh.cuh): row lane >> 2's codes q - 32 of 32-block ib (exact in fp16), each
// 16-step scaled by its own 16 values' d * scale (F::kSplit)
struct HQ6 {
    template <int NT>
    using Slab = Q6Slab<NT>;
    static constexpr bool kMin = false, kSplit = true;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        load_q6<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const uint32_t lo = pick(ib < 4 ? s.lo[j][0] : s.lo[j][1], ib);
        const uint32_t h = pick(s.hi[j], ib >> 1) >> (4 * (ib & 1));
        const uint32_t w0 = (lo & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
        const uint32_t w1 = ((lo >> 4) & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
        hgemm::s8_h2(__vsub4(w0, 0x20202020u), b[0], b[1]);
        hgemm::s8_h2(__vsub4(w1, 0x20202020u), b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 group(const Slab<NT>& s, int j, int g) {
        const float dA = __half2float(__ushort_as_half((unsigned short)(s.d[j] & 0xFFFFu)));
        const float dB = __half2float(__ushort_as_half((unsigned short)(s.d[j] >> 16)));
        return make_float2(dA * sc8(s.sc[j][0], g), dB * sc8(s.sc[j][1], g));
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return group<NT>(s, j, 2 * ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale_hi(const Slab<NT>& s, int j, int ib) {
        return group<NT>(s, j, 2 * ib + 1);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>&, int, int) {
        return make_float2(0.0f, 0.0f);
    }
};

// Q6_K for the int8 chunk matmul (mmq.cuh): codes q - 32 as int8, each 16's d * scale
struct Q6I {
    template <int NT>
    using Slab = Q6Slab<NT>;
    static constexpr bool kMin = false, kSplit = true;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        load_q6<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static int2 codes8(const Slab<NT>& s, int j, int ib) {
        const uint32_t lo = pick(ib < 4 ? s.lo[j][0] : s.lo[j][1], ib);
        const uint32_t h = pick(s.hi[j], ib >> 1) >> (4 * (ib & 1));
        const uint32_t w0 = (lo & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
        const uint32_t w1 = ((lo >> 4) & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
        return make_int2((int)__vsub4(w0, 0x20202020u), (int)__vsub4(w1, 0x20202020u));
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return HQ6::group<NT>(s, j, 2 * ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale_hi(const Slab<NT>& s, int j, int ib) {
        return HQ6::group<NT>(s, j, 2 * ib + 1);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>&, int, int) {
        return make_float2(0.0f, 0.0f);
    }
};

}  // namespace

void mmq_q6k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, const float2* sc, int nwin, float* y,
             cudaStream_t st) {
    i8q::launch<Q6I, 8>(W, n_out, K, frag, sc, nwin, y, st, "mmq q6k");
}

void mmh_q6k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, int nwin, float* y, cudaStream_t st) {
    hgemm::launch<HQ6, 8>(W, n_out, K, frag, nwin, y, st, "mmh q6k");
}

uint64_t tiled_q6k_bytes(int64_t n_out, int K) {
    return (uint64_t)((n_out + 7) / 8) * (K / 256) * kTile;
}

void tile_q6k(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st) {
    if (K % 256 != 0) throw std::runtime_error("tile_q6k: K must be a multiple of 256");
    k_tile_q6k<<<dim3((unsigned)((n_out + 7) / 8), (unsigned)(K / 256)), 32, 0, st>>>(src, n_out, K / 256, dst);
    check("tile");
}

void mmv_q6k(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st) {
    if (n_out % 16 != 0 || K % 256 != 0 || a.K != K || a.T < 1 || a.T > 16)
        throw std::runtime_error("mmv_q6k: bad shape");
    const bool hi = a.T > 8;
    const uint4* nf = nullptr;
    const float4* ns = nullptr;
    // a deep matrix of few rows (Muse Glimmer's FFN down): 16 rows a block, 8 warps over K, so the card fills
    if (n_out < 16384 && K >= 8192) {
        if (hi)
            k_mmv_q6k<2, 8, true, 1>
                <<<(unsigned)(n_out / 16), 256, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, nf, ns, 0, y, nullptr);
        else
            k_mmv_q6k<2, 8, false, 1>
                <<<(unsigned)(n_out / 16), 256, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, nf, ns, 0, y, nullptr);
        check("q6k");
        return;
    }
    if (n_out % 32 == 0 && hi)
        k_mmv_q6k<4, 4, true, 1>
            <<<(unsigned)(n_out / 32), 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, nf, ns, 0, y, nullptr);
    else if (n_out % 32 == 0)
        k_mmv_q6k<4, 4, false, 1>
            <<<(unsigned)(n_out / 32), 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, nf, ns, 0, y, nullptr);
    else if (hi)
        k_mmv_q6k<2, 4, true, 1>
            <<<(unsigned)(n_out / 16), 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, nf, ns, 0, y, nullptr);
    else
        k_mmv_q6k<2, 4, false, 1>
            <<<(unsigned)(n_out / 16), 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, nf, ns, 0, y, nullptr);
    check("q6k");
}

void mmv_q6k_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                  cudaStream_t st) {
    if (n_out % 32 != 0 || K % 256 != 0 || a.K != K || b.K != K || a.T != 16 || b.T < 1 || b.T > 16)
        throw std::runtime_error("mmv_q6k_pair: rows a multiple of 32, 16 tokens in a and 1 to 16 in b");
    k_mmv_q6k<4, 4, true, 2>
        <<<(unsigned)(n_out / 32), 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, b.frag, b.scale, b.T, ya, yb);
    check("q6k pair");
}

}  // namespace q4
