// The int8 tensor-core matmul's weight formats and its inner loop, shared by the matmul kernels and the fused ones.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#include "mma.cuh"

namespace q4::i8 {

// bytes per (8-row tile, super-block of 256) of the tiled formats
constexpr int kIq4Tile = 1088, kIq4NlTile = 1152, kQ8Tile = 2176;

// A tiled word holds the 4-bit codes of k = 4c..4c+3 in its low half and of k = 4c+16..4c+19 in its high half, one
// per nibble, so each half is a byte_perm selector into the 16-entry IQ4_NL codebook (bit 3 picks the upper 8).
__device__ __forceinline__ uint32_t iq4_half(uint32_t sel) {
    constexpr uint32_t e0 = 0xBFAD9881u, e4 = 0xF6EADDCFu, e8 = 0x26190D01u, e12 = 0x71594535u;
    return __byte_perm(__byte_perm(e0, e4, sel), __byte_perm(e8, e12, sel), 0x3210u | ((sel >> 1) & 0x4444u));
}

__device__ __forceinline__ int2 iq4_lut(uint32_t w) {
    return make_int2((int)iq4_half(w), (int)iq4_half(w >> 16));
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ float sub_scale(uint32_t dsh, uint32_t sl, int ib) {
    const float d = __half2float(__ushort_as_half((unsigned short)(dsh & 0xFFFFu)));
    const int ls = (int)(((sl >> (4 * ib)) & 0xFu) | (((dsh >> (16 + 2 * ib)) & 3u) << 4));
    return d * (float)(ls - 32);
}

// A weight format of the int8 kernel: kTile bytes per (8-row tile, super-block of 256); a lane's slab of NT tiles,
// the two B-fragment words of 32-block ib, and the scales of the lane's two output rows (2c, 2c + 1) for that block.
struct Iq4Fmt {
    static constexpr int kTile = kIq4Tile;
    static constexpr bool kMin = false, kGroup16 = false;
    template <int NT>
    struct Slab {
        uint4 q[NT][2];
        uint4 h[NT];  // headers of rows 2c and 2c + 1
    };
    template <int NT>
    __device__ static void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb, int lane) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const uint8_t* t = W + ((uint64_t)(tile0 + j) * nsb + sb) * kTile;
            s.q[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane));
            s.q[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane) + 1);
            s.h[j] = __ldg(reinterpret_cast<const uint4*>(t + 1024 + 16 * (lane & 3)));
        }
    }
    template <int NT>
    __device__ static int2 codes(const Slab<NT>& s, int j, int ib) {
        return iq4_lut(word(s.q[j][ib >> 2], ib & 3));
    }
    template <int NT>
    __device__ static float2 scales(const Slab<NT>& s, int j, int ib) {
        return make_float2(sub_scale(s.h[j].x, s.h[j].y, ib), sub_scale(s.h[j].z, s.h[j].w, ib));
    }
};

// Tiled IQ4_NL: the codes as tiled IQ4_XS, then each row's 8 block scales (fp16, 16 B a row): lane (n, c) reads those
// of rows 2c and 2c + 1.
struct Iq4NlFmt {
    static constexpr int kTile = kIq4NlTile;
    static constexpr bool kMin = false, kGroup16 = false;
    template <int NT>
    struct Slab {
        uint4 q[NT][2];
        uint4 h[NT][2];  // the 8 scales of rows 2c and 2c + 1
    };
    template <int NT>
    __device__ static void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb, int lane) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const uint8_t* t = W + ((uint64_t)(tile0 + j) * nsb + sb) * kTile;
            s.q[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane));
            s.q[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 32 * lane) + 1);
            s.h[j][0] = __ldg(reinterpret_cast<const uint4*>(t + 1024 + 32 * (lane & 3)));
            s.h[j][1] = __ldg(reinterpret_cast<const uint4*>(t + 1024 + 32 * (lane & 3)) + 1);
        }
    }
    template <int NT>
    __device__ static int2 codes(const Slab<NT>& s, int j, int ib) {
        return iq4_lut(word(s.q[j][ib >> 2], ib & 3));
    }
    template <int NT>
    __device__ static float2 scales(const Slab<NT>& s, int j, int ib) {
        auto at = [ib](const uint4& v) {
            const uint32_t w = word(v, ib >> 1);
            return __half2float(__ushort_as_half((unsigned short)((ib & 1) ? w >> 16 : w & 0xFFFFu)));
        };
        return make_float2(at(s.h[j][0]), at(s.h[j][1]));
    }
};

// Tiled Q8_0: per (8-row tile, super-block) 2 KB of codes, lane (n, c) owning 64 B (per 32-block the bytes 4c..4c+3
// and 4c+16..4c+19 of row n), then the fp16 scales of the 8 rows, 16 B a row. Same bytes, MMA order.
struct Q8Fmt {
    static constexpr int kTile = kQ8Tile;
    static constexpr bool kMin = false, kGroup16 = false;
    template <int NT>
    struct Slab {
        uint4 q[NT][4];
        uint4 d[NT][2];  // the 8 block scales of rows 2c and 2c + 1
    };
    template <int NT>
    __device__ static void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb, int lane) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const uint4* t = reinterpret_cast<const uint4*>(W + ((uint64_t)(tile0 + j) * nsb + sb) * kTile);
#pragma unroll
            for (int i = 0; i < 4; ++i) s.q[j][i] = __ldg(t + 4 * lane + i);
            s.d[j][0] = __ldg(t + 128 + 2 * (lane & 3));
            s.d[j][1] = __ldg(t + 128 + 2 * (lane & 3) + 1);
        }
    }
    template <int NT>
    __device__ static int2 codes(const Slab<NT>& s, int j, int ib) {
        const uint4& v = s.q[j][ib >> 1];
        return (ib & 1) ? make_int2((int)v.z, (int)v.w) : make_int2((int)v.x, (int)v.y);
    }
    template <int NT>
    __device__ static float2 scales(const Slab<NT>& s, int j, int ib) {
        auto half_at = [ib](const uint4& v) {
            const uint32_t w = word(v, ib >> 1);
            return __half2float(__ushort_as_half((unsigned short)((ib & 1) ? w >> 16 : w & 0xFFFFu)));
        };
        return make_float2(half_at(s.d[j][0]), half_at(s.d[j][1]));
    }
};

// One warp's sums for weight tiles [tile0, tile0 + NT) over super-blocks [s0, s1) against the window's int8
// activations (frag / scale, nkb 32-blocks of K): acc[j][u] holds C rows 2c + (u & 1) of tile j, tokens n (u < 2) and
// n + 8. HI: tokens 8..15 present.
template <class F, int NT, bool HI>
__device__ __forceinline__ void tile_sums(const uint8_t* __restrict__ W, int64_t tile0, int nsb, int s0, int s1,
                                          const uint4* __restrict__ frag, const float4* __restrict__ scale, int nkb,
                                          int lane, float (&acc)[NT][4]) {
    static_assert(!F::kMin && !F::kGroup16, "tile_sums: formats with a scale per 32-block, no minimums");
    const int n = lane >> 2;
    const uint4* f0p = frag + lane;
    const uint4* f1p = frag + (uint64_t)nkb * 32 + lane;
    const float4* scp = scale + n;
    typename F::template Slab<NT> cur, nxt;
    if (s0 < s1) F::load(cur, W, tile0, nsb, s0, lane);
    for (int sb = s0; sb < s1; ++sb) {
        if (sb + 1 < s1) F::load(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int kb = sb * 8 + ib;
            const uint4 f0 = __ldg(f0p + kb * 32);
            const float4 sc = __ldg(scp + kb * 8);
            if constexpr (!HI) {
                // up to 8 tokens: the tile's rows 8-15 carry their residual terms, so one MMA gives both parts
                const int ap[4] = {(int)f0.x, (int)f0.z, (int)f0.y, (int)f0.w};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int2 bv = F::codes(cur, j, ib);
                    const float2 sw = F::scales(cur, j, ib);
                    int c[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                    mma_s8(c, ap, bv.x, bv.y);
                    const float v0 = __int_as_float(c[0]) - kMagic, v1 = __int_as_float(c[1]) - kMagic,
                                r0 = __int_as_float(c[2]) - kMagic, r1 = __int_as_float(c[3]) - kMagic;
                    acc[j][0] = fmaf(sw.x, fmaf(v0, sc.x, r0 * sc.y), acc[j][0]);
                    acc[j][1] = fmaf(sw.y, fmaf(v1, sc.x, r1 * sc.y), acc[j][1]);
                }
                continue;
            }
            const uint4 f1 = __ldg(f1p + kb * 32);
            const int a[4] = {(int)f0.x, (int)f1.x, (int)f0.y, (int)f1.y};
            const int ar[4] = {(int)f0.z, (int)f1.z, (int)f0.w, (int)f1.w};
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int2 bv = F::codes(cur, j, ib);
                const float2 sw = F::scales(cur, j, ib);
                const float sA = sw.x, sB = sw.y;
                int ci[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                int cr[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                mma_s8(ci, a, bv.x, bv.y);
                mma_s8(cr, ar, bv.x, bv.y);
                const float s4[4] = {sA, sB, sA, sB}, dx[4] = {sc.x, sc.x, sc.z, sc.z},
                            dr[4] = {sc.y, sc.y, sc.w, sc.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float vi = __int_as_float(ci[u]) - kMagic, vr = __int_as_float(cr[u]) - kMagic;
                    acc[j][u] = fmaf(s4[u], fmaf(vi, dx[u], vr * dr[u]), acc[j][u]);
                }
            }
        }
        if (sb + 1 < s1) cur = nxt;
    }
}

// tile_sums on the one-plane path (up to 8 tokens) with the lane's token tk taken from anywhere in the window's 16
// (its fragment and scale by index): each token's sums are those of the window path
__device__ __forceinline__ void mma16_s8(int (&c)[4], int a0, int a1, int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

template <class F, int NT>
__device__ __forceinline__ void tile_sums_routed(const uint8_t* __restrict__ W, int64_t tile0, int nsb, int s0, int s1,
                                                 const uint4* __restrict__ frag, const float4* __restrict__ scale,
                                                 int nkb, int lane, int tk, float (&acc)[NT][4]) {
    const uint4* fp = frag + (uint64_t)(tk >> 3) * nkb * 32 + 4 * (tk & 7) + (lane & 3);
    const float4* scp = scale + (tk & 7);
    const bool hi = tk >= 8;
    typename F::template Slab<NT> cur, nxt;
    if (s0 < s1) F::load(cur, W, tile0, nsb, s0, lane);
    for (int sb = s0; sb < s1; ++sb) {
        if (sb + 1 < s1) F::load(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int kb = sb * 8 + ib;
            const uint4 f0 = __ldg(fp + kb * 32);
            const float4 s4 = __ldg(scp + kb * 8);
            const float2 sc = hi ? make_float2(s4.z, s4.w) : make_float2(s4.x, s4.y);
            const int ap[4] = {(int)f0.x, (int)f0.z, (int)f0.y, (int)f0.w};
            // the token's activation sum over this 32-block, for the formats with minimums
            float sx = 0.0f;
            if constexpr (F::kMin) {
                constexpr int kOnes = 0x01010101;
                int so[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                mma_s8(so, ap, kOnes, kOnes);
                sx = (__int_as_float(so[0]) - kMagic) * sc.x + (__int_as_float(so[2]) - kMagic) * sc.y;
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int2 bv = F::codes(cur, j, ib);
                if constexpr (F::kGroup16) {  // a scale per 16-group: each half on its own
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 sw = F::scales16(cur, j, ib, h);
                        int c[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                        mma16_s8(c, h ? ap[2] : ap[0], h ? ap[3] : ap[1], h ? bv.y : bv.x);
                        const float v0 = __int_as_float(c[0]) - kMagic, v1 = __int_as_float(c[1]) - kMagic,
                                    r0 = __int_as_float(c[2]) - kMagic, r1 = __int_as_float(c[3]) - kMagic;
                        acc[j][0] = fmaf(sw.x, fmaf(v0, sc.x, r0 * sc.y), acc[j][0]);
                        acc[j][1] = fmaf(sw.y, fmaf(v1, sc.x, r1 * sc.y), acc[j][1]);
                    }
                } else {
                    const float2 sw = F::scales(cur, j, ib);
                    int c[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                    mma_s8(c, ap, bv.x, bv.y);
                    const float v0 = __int_as_float(c[0]) - kMagic, v1 = __int_as_float(c[1]) - kMagic,
                                r0 = __int_as_float(c[2]) - kMagic, r1 = __int_as_float(c[3]) - kMagic;
                    acc[j][0] = fmaf(sw.x, fmaf(v0, sc.x, r0 * sc.y), acc[j][0]);
                    acc[j][1] = fmaf(sw.y, fmaf(v1, sc.x, r1 * sc.y), acc[j][1]);
                    if constexpr (F::kMin) {
                        const float2 mn = F::mins(cur, j, ib);
                        acc[j][0] = fmaf(-mn.x, sx, acc[j][0]);
                        acc[j][1] = fmaf(-mn.y, sx, acc[j][1]);
                    }
                }
            }
        }
        if (sb + 1 < s1) cur = nxt;
    }
}

}  // namespace q4::i8
