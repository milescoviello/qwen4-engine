// mmv.cu - see mmv.cuh.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mma.cuh"
#include "mmv.cuh"

namespace q4 {
namespace {

__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// one warp per (token, 32-block); lane k writes its two int8 terms into the A-fragment slots
// SWIGLU: x holds per token [gate(K) | up(K)] and the value quantized is silu(gate) * up
template <bool SWIGLU>
__global__ void k_quant_act(const float* __restrict__ x, int T, int K, int nt, uint8_t* frag, float* scale,
                            const int* count, int64_t x_stride) {
    const int nkb = K / 32;
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= nt * nkb || (count != nullptr && (int)blockIdx.y >= *count)) return;
    x += blockIdx.y * x_stride;
    frag += (uint64_t)blockIdx.y * 2 * nkb * 32 * 16;
    scale += (uint64_t)blockIdx.y * nkb * 8 * 4;
    const int t = w / nkb, kb = w % nkb, k = threadIdx.x & 31;
    float v = 0.0f;
    if (t < T) {
        if (SWIGLU) {
            const float g = x[(int64_t)t * 2 * K + kb * 32 + k], u = x[(int64_t)t * 2 * K + K + kb * 32 + k];
            v = g / (1.0f + expf(-g)) * u;
        } else {
            v = x[(int64_t)t * K + kb * 32 + k];
        }
    }
    const float amax = wmax(fabsf(v));
    const float dx = amax / 127.0f;
    const float q = amax > 0.0f ? rintf(v / dx) : 0.0f;
    const float r = v - dx * q;
    const float ar = wmax(fabsf(r));
    const float dr = ar / 127.0f;
    const float qr = ar > 0.0f ? rintf(r / dr) : 0.0f;
    const int dlane = 4 * (t & 7) + ((k & 15) >> 2), half = k >> 4;
    uint8_t* f = frag + (((uint64_t)(t >> 3) * nkb + kb) * 32 + dlane) * 16 + (k & 3);
    f[4 * half] = (uint8_t)(int8_t)q;
    f[8 + 4 * half] = (uint8_t)(int8_t)qr;
    if (k == 0) {
        float* sc = scale + ((uint64_t)kb * 8 + (t & 7)) * 4 + 2 * (t >> 3);
        sc[0] = dx;
        sc[1] = dr;
    }
}

// bytes per (8-row tile, super-block of 256) of the tiled formats
constexpr int kIq4Tile = 1088, kQ8Tile = 2176;

// A tiled word holds the 4-bit codes of k = 4c..4c+3 in its low half and of k = 4c+16..4c+19 in its high half, one
// per nibble, so each half is a byte_perm selector into the 16-entry IQ4_NL codebook (bit 3 picks the upper 8).
__device__ __forceinline__ uint32_t iq4_half(uint32_t sel) {
    constexpr uint32_t e0 = 0xBFAD9881u, e4 = 0xF6EADDCFu, e8 = 0x26190D01u, e12 = 0x71594535u;
    return __byte_perm(__byte_perm(e0, e4, sel), __byte_perm(e8, e12, sel), 0x3210u | ((sel >> 1) & 0x4444u));
}

__device__ __forceinline__ int2 iq4_lut(uint32_t w) {
    return make_int2((int)iq4_half(w), (int)iq4_half(w >> 16));
}

// the GGUF word (byte j: code of k = 4c+j in the low nibble, of 4c+16+j in the high one) to the tiled one
__device__ __forceinline__ uint32_t iq4_selectors(uint32_t g) {
    uint32_t w = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w |= ((g >> (8 * j)) & 0xFu) << (4 * j);
        w |= ((g >> (8 * j + 4)) & 0xFu) << (16 + 4 * j);
    }
    return w;
}

// Tiled IQ4_XS: per (8-row tile, super-block) 1 KB of codes, lane (n, c) owning the 8 words at bytes 16 ib + 4 c of
// row n (one per 32-block), then 64 B of headers (d, scales_h, scales_l per row). Same bytes, MMA order.
__global__ void k_tile_iq4xs(const uint8_t* __restrict__ src, int64_t n_out, int nsb, uint8_t* __restrict__ dst) {
    const int64_t tile = blockIdx.x;
    const int sb = blockIdx.y, lane = threadIdx.x, n = lane >> 2, c = lane & 3;
    const int64_t row = tile * 8 + n;
    const uint8_t* s = src + (uint64_t)row * nsb * 136 + (uint64_t)sb * 136;
    uint8_t* t = dst + ((uint64_t)tile * nsb + sb) * kIq4Tile;
    uint32_t w[8];
#pragma unroll
    for (int ib = 0; ib < 8; ++ib)
        w[ib] = row < n_out ? iq4_selectors(*reinterpret_cast<const uint32_t*>(s + 8 + 16 * ib + 4 * c)) : 0u;
    uint4* q = reinterpret_cast<uint4*>(t + 32 * lane);
    q[0] = make_uint4(w[0], w[1], w[2], w[3]);
    q[1] = make_uint4(w[4], w[5], w[6], w[7]);
    if (c == 0)
        *reinterpret_cast<uint2*>(t + 1024 + 8 * n) =
            row < n_out ? *reinterpret_cast<const uint2*>(s) : make_uint2(0, 0);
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

// Tiled Q8_0: per (8-row tile, super-block) 2 KB of codes, lane (n, c) owning 64 B (per 32-block the bytes 4c..4c+3
// and 4c+16..4c+19 of row n), then the fp16 scales of the 8 rows, 16 B a row. Same bytes, MMA order.
struct Q8Fmt {
    static constexpr int kTile = kQ8Tile;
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

__global__ void k_tile_q8(const uint8_t* __restrict__ src, int64_t n_out, int nsb, uint8_t* __restrict__ dst) {
    const int64_t tile = blockIdx.x;
    const int sb = blockIdx.y, lane = threadIdx.x, n = lane >> 2, c = lane & 3;
    const int64_t row = tile * 8 + n;
    uint8_t* t = dst + ((uint64_t)tile * nsb + sb) * Q8Fmt::kTile;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* blk = src + ((uint64_t)row * nsb * 8 + sb * 8 + ib) * 34;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                t[64 * lane + 8 * ib + 4 * h + e] = row < n_out ? blk[2 + 16 * h + 4 * c + e] : 0;
        if (c == 0)
#pragma unroll
            for (int e = 0; e < 2; ++e) t[2048 + 16 * n + 2 * ib + e] = row < n_out ? blk[e] : 0;
    }
}

// tiles [blockIdx.x * NT, +NT); KS warps split the super-blocks and add their sums in warp order
// HI: tokens 8..15 present (T > 8); without them the second half of the activation fragment is zeros and not read
template <class F, int NT, int KS, bool HI>
__global__ void __launch_bounds__(32 * KS)
    k_mmv_int8(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint4* __restrict__ frag,
               const float4* __restrict__ scale, int T, float* __restrict__ y, MmvBatch b) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, c = lane & 3;
    const int nsb = K / 256, nkb = K / 32;
    const int64_t ctas_per_mat = (n_out / 8) / NT;
    const int slot = (int)(blockIdx.x / ctas_per_mat);
    if (b.count != nullptr && slot >= *b.count) return;
    const int64_t mat = b.ids != nullptr ? b.ids[slot] : slot;
    const int64_t tile_local = (blockIdx.x % ctas_per_mat) * NT;
    const int64_t tile0 = mat * (n_out / 8) + tile_local;
    frag += slot * b.frag_stride;
    scale += slot * b.scale_stride;
    y += slot * b.y_stride;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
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
            const uint4 f1 = HI ? __ldg(f1p + kb * 32) : make_uint4(0, 0, 0, 0);
            const float4 sc = __ldg(scp + kb * 8);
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
            const int t = (u < 2) ? n : n + 8;
            const int64_t row = (tile_local + j) * 8 + 2 * c + (u & 1);
            if (t < T && row < n_out) y[(int64_t)t * n_out + row] = v;
        }
}

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmv ") + w + ": " + cudaGetErrorString(e));
}

}  // namespace

uint64_t qact_frag_bytes(int K) {
    return 2ull * (K / 32) * 32 * 16;
}
uint64_t qact_scale_bytes(int K) {
    return (uint64_t)(K / 32) * 8 * 16;
}

void quantize_act(const float* x, int T, int K, QAct& a, cudaStream_t st) {
    quantize_act_batch(x, T, K, a, nullptr, 1, 0, false, st);
}

void quantize_act_batch(const float* x, int T, int K, QAct& a, const int* count, int n_slots, int64_t x_stride,
                        bool swiglu, cudaStream_t st) {
    if (K % 32 != 0 || T < 1 || T > 16) throw std::runtime_error("quantize_act: K a multiple of 32, 1 to 16 tokens");
    constexpr int nt = 16;  // both planes always: an unconditional plane-1 load schedules better than a branch
    const dim3 grid((nt * (K / 32) + 7) / 8, n_slots);
    uint8_t* f = reinterpret_cast<uint8_t*>(a.frag);
    float* sc = reinterpret_cast<float*>(a.scale);
    if (swiglu)
        k_quant_act<true><<<grid, 256, 0, st>>>(x, T, K, nt, f, sc, count, x_stride);
    else
        k_quant_act<false><<<grid, 256, 0, st>>>(x, T, K, nt, f, sc, count, x_stride);
    a.T = T;
    a.K = K;
    check("quantize");
}

uint64_t tiled_iq4xs_bytes(int64_t n_out, int K) {
    return (uint64_t)((n_out + 7) / 8) * (K / 256) * Iq4Fmt::kTile;
}

void tile_iq4xs(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st) {
    if (K % 256 != 0) throw std::runtime_error("tile_iq4xs: K must be a multiple of 256");
    k_tile_iq4xs<<<dim3((unsigned)((n_out + 7) / 8), (unsigned)(K / 256)), 32, 0, st>>>(src, n_out, K / 256, dst);
    check("tile");
}

template <class F, int NT, int KS>
void launch_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                 cudaStream_t st) {
    if (rows % (8 * NT) != 0) throw std::runtime_error("mmv int8: rows must be a multiple of 8 * NT");
    if (K % 256 != 0 || a.K != K)
        throw std::runtime_error("mmv int8: K must be a multiple of 256 and match the activations");
    if (a.T < 1 || a.T > 16) throw std::runtime_error("mmv int8: 1 to 16 tokens");
    const unsigned grid = (unsigned)(rows / 8 / NT * n_slots);
    if (a.T > 8)
        k_mmv_int8<F, NT, KS, true><<<grid, 32 * KS, 0, st>>>(W, rows, K, a.frag, a.scale, a.T, y, b);
    else
        k_mmv_int8<F, NT, KS, false><<<grid, 32 * KS, 0, st>>>(W, rows, K, a.frag, a.scale, a.T, y, b);
    check("int8");
}

template <class F>
void mmv_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
              cudaStream_t st) {
    if (K < 1024)
        launch_int8<F, 2, 1>(W, rows, K, a, y, b, n_slots, st);
    else
        launch_int8<F, 2, 4>(W, rows, K, a, y, b, n_slots, st);
}

void mmv_iq4xs(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st) {
    mmv_iq4xs_batch(W, n_out, K, a, y, MmvBatch{}, 1, st);
}

void mmv_iq4xs_batch(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     cudaStream_t st) {
    mmv_int8<Iq4Fmt>(W, rows, K, a, y, b, n_slots, st);
}

uint64_t tiled_q8_bytes(int64_t n_out, int K) {
    return (uint64_t)((n_out + 7) / 8) * (K / 256) * Q8Fmt::kTile;
}

void tile_q8(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st) {
    if (K % 256 != 0) throw std::runtime_error("tile_q8: K must be a multiple of 256");
    k_tile_q8<<<dim3((unsigned)((n_out + 7) / 8), (unsigned)(K / 256)), 32, 0, st>>>(src, n_out, K / 256, dst);
    check("tile q8");
}

void mmv_q8(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st) {
    mmv_int8<Q8Fmt>(W, n_out, K, a, y, MmvBatch{}, 1, st);
}

}  // namespace q4
