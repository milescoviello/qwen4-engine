// K-quant weight formats for the int8 window kernels (int8mm.cuh) and the fp16 chunk kernels (mmh.cuh): Q5_K, Q6_K.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "mmh.cuh"

namespace q4 {
namespace q5k {

// Tiled Q5_K, per (8-row tile, super-block): 1 KB of 4-bit codes (lane (n, c), one word per 32-block: byte j holds
// k = 4c+j low and 4c+16+j high), 256 B of fifth bits (one byte per 32-block: bits 0-3 for 4c+j, 4-7 for 4c+16+j),
// then the 8 rows' 16-byte headers (d, dmin, 12 bytes of scales). 1408 B = 8 x 176.
constexpr int kBlock = 176, kTile = 1408;

template <int NT>
struct Slab {
    uint4 q[NT][2];
    uint2 hb[NT];
    uint4 h[NT][2];  // headers of rows 2c and 2c + 1
};

template <int NT>
__device__ __forceinline__ void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb,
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
__device__ __forceinline__ void scale(const uint4& h, int ib, float& dsc, float& dm) {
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

// row lane >> 2's codes (0..31) of 32-block ib as the int8 B fragment's two words
template <int NT>
__device__ __forceinline__ int2 codes(const Slab<NT>& s, int j, int ib) {
    const uint32_t w = pick(ib < 4 ? s.q[j][0] : s.q[j][1], ib);
    const uint32_t hb = ((ib < 4 ? s.hb[j].x : s.hb[j].y) >> (8 * (ib & 3))) & 0xFFu;
    return make_int2((int)((w & 0x0F0F0F0Fu) | spread4(hb & 0xFu)), (int)(((w >> 4) & 0x0F0F0F0Fu) | spread4(hb >> 4)));
}

}  // namespace q5k

namespace q6k {

// Tiled Q6_K, per (8-row tile, super-block): 1 KB of low 4 bits (lane (n, c), one word per 32-block: byte j holds
// k = 4c+j low and 16+4c+j high), 512 B of high 2 bits (one word per two 32-blocks: byte j bits 0-1 / 2-3 for the
// even block's k = 4c+j / 16+4c+j, 4-7 the same for the odd block), 128 B of int8 scales, 16 B of d. 8 x 210 B.
constexpr int kBlock = 210, kTile = 1680;

template <int NT>
struct Slab {
    uint4 lo[NT][2];
    uint4 hi[NT];
    uint4 sc[NT][2];  // int8 scales of rows 2c and 2c + 1
    uint32_t d[NT];   // their d, fp16 pair
};

template <int NT>
__device__ __forceinline__ void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb,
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

__device__ __forceinline__ float sc8(const uint4& v, int g) {
    return (float)(int8_t)((q5k::pick(v, g >> 2) >> (8 * (g & 3))) & 0xFF);
}

// row lane >> 2's codes of 32-block ib, less 32 (-32..31), as the int8 B fragment's two words (k 4c.., 16+4c..)
template <int NT>
__device__ __forceinline__ int2 codes(const Slab<NT>& s, int j, int ib) {
    const uint32_t w = q5k::pick(ib < 4 ? s.lo[j][0] : s.lo[j][1], ib);
    const uint32_t hw = q5k::pick(s.hi[j], ib >> 1) >> (4 * (ib & 1));
    const uint32_t q0 = (w & 0x0F0F0F0Fu) | ((hw & 0x03030303u) << 4);
    const uint32_t q1 = ((w >> 4) & 0x0F0F0F0Fu) | (((hw >> 2) & 0x03030303u) << 4);
    return make_int2((int)__vsub4(q0, 0x20202020u), (int)__vsub4(q1, 0x20202020u));
}

// d * scale of rows 2c and 2c + 1 for 16-group 2 ib + h
template <int NT>
__device__ __forceinline__ float2 scales16(const Slab<NT>& s, int j, int ib, int h) {
    const int g = 2 * ib + h;
    return make_float2(__half2float(__ushort_as_half((unsigned short)(s.d[j] & 0xFFFFu))) * sc8(s.sc[j][0], g),
                       __half2float(__ushort_as_half((unsigned short)(s.d[j] >> 16))) * sc8(s.sc[j][1], g));
}

}  // namespace q6k

namespace i8 {

// Q5_K for the int8 window kernels: codes 0..31, per row and 32-block a scale and a minimum (weights d q - m)
struct Q5Fmt {
    static constexpr int kTile = q5k::kTile;
    static constexpr bool kMin = true, kGroup16 = false;
    template <int NT>
    using Slab = q5k::Slab<NT>;
    template <int NT>
    __device__ static void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb, int lane) {
        q5k::load<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ static int2 codes(const Slab<NT>& s, int j, int ib) {
        return q5k::codes<NT>(s, j, ib);
    }
    template <int NT>
    __device__ static float2 scales(const Slab<NT>& s, int j, int ib) {
        float dA, mA, dB, mB;
        q5k::scale(s.h[j][0], ib, dA, mA);
        q5k::scale(s.h[j][1], ib, dB, mB);
        return make_float2(dA, dB);
    }
    template <int NT>
    __device__ static float2 mins(const Slab<NT>& s, int j, int ib) {
        float dA, mA, dB, mB;
        q5k::scale(s.h[j][0], ib, dA, mA);
        q5k::scale(s.h[j][1], ib, dB, mB);
        return make_float2(mA, mB);
    }
};

// Q6_K for the int8 window kernels: codes -32..31, a scale per row and 16-group (two per 32-block)
struct Q6Fmt {
    static constexpr int kTile = q6k::kTile;
    static constexpr bool kMin = false, kGroup16 = true;
    template <int NT>
    using Slab = q6k::Slab<NT>;
    template <int NT>
    __device__ static void load(Slab<NT>& s, const uint8_t* __restrict__ W, int64_t tile0, int nsb, int sb, int lane) {
        q6k::load<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ static int2 codes(const Slab<NT>& s, int j, int ib) {
        return q6k::codes<NT>(s, j, ib);
    }
    template <int NT>
    __device__ static float2 scales16(const Slab<NT>& s, int j, int ib, int h) {
        return q6k::scales16<NT>(s, j, ib, h);
    }
};

}  // namespace i8

namespace hgemm {

// Q5_K for the fp16 chunk matmul: row lane >> 2's weights d q - m of 32-block ib, its (d, m) from the lane holding
// that row's header
struct HQ5 {
    static constexpr bool kMin = true, kGroup16 = false;
    using I8 = i8::Q5Fmt;
    template <int NT>
    using Slab = q5k::Slab<NT>;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        q5k::load<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const int2 q = q5k::codes<NT>(s, j, ib);
        u8_h2((uint32_t)q.x, b[0], b[1]);
        u8_h2((uint32_t)q.y, b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return i8::Q5Fmt::scales<NT>(s, j, ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>& s, int j, int ib) {
        return i8::Q5Fmt::mins<NT>(s, j, ib);
    }
};

// Q6_K for the fp16 chunk matmul: row lane >> 2's codes less 32 of 32-block ib, a scale per row and 16-step
struct HQ6 {
    static constexpr bool kMin = false, kGroup16 = true;
    using I8 = i8::Q6Fmt;
    template <int NT>
    using Slab = q6k::Slab<NT>;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        q6k::load<NT>(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const int2 q = q6k::codes<NT>(s, j, ib);
        s8_h2((uint32_t)q.x, b[0], b[1]);
        s8_h2((uint32_t)q.y, b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale16(const Slab<NT>& s, int j, int ib, int st) {
        return q6k::scales16<NT>(s, j, ib, st);
    }
};

}  // namespace hgemm
}  // namespace q4
