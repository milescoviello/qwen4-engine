#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "int8mm.cuh"
#include "mma.cuh"
#include "mmv.cuh"

namespace q4 {
namespace {

using i8::Iq4Fmt;
using i8::Iq4NlFmt;
using i8::kIq4Tile;
using i8::kQ8Tile;
using i8::Q8Fmt;

__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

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

// Tiled IQ4_NL: the codes as tiled IQ4_XS (from 18-byte blocks: fp16 d, 16 code bytes), then 16 B a row of its 8 block
// scales
__global__ void k_tile_iq4nl(const uint8_t* __restrict__ src, int64_t n_out, int nsb, uint8_t* __restrict__ dst) {
    const int64_t tile = blockIdx.x;
    const int sb = blockIdx.y, lane = threadIdx.x, n = lane >> 2, c = lane & 3;
    const int64_t row = tile * 8 + n;
    const uint8_t* s = src + ((uint64_t)row * nsb + sb) * 8 * 18;
    uint8_t* t = dst + ((uint64_t)tile * nsb + sb) * i8::kIq4NlTile;
    uint32_t w[8];
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* q = s + 18 * ib + 2 + 4 * c;
        w[ib] = row < n_out
                    ? iq4_selectors((uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24)
                    : 0u;
    }
    uint4* q = reinterpret_cast<uint4*>(t + 32 * lane);
    q[0] = make_uint4(w[0], w[1], w[2], w[3]);
    q[1] = make_uint4(w[4], w[5], w[6], w[7]);
    if (c < 2) {
        uint16_t d[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            d[k] = row < n_out ? (uint16_t)(s[18 * (4 * c + k)] | s[18 * (4 * c + k) + 1] << 8) : 0;
        *reinterpret_cast<uint2*>(t + 1024 + 16 * n + 8 * c) =
            make_uint2((uint32_t)d[0] | (uint32_t)d[1] << 16, (uint32_t)d[2] | (uint32_t)d[3] << 16);
    }
}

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

// HI: tokens 8..15 present (T > 8); without them the second half of the activation fragment is zeros and not read
template <class F, int NT, int KS, bool HI, bool AT>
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
    int64_t tile0 = mat * (n_out / 8) + tile_local;
    if constexpr (AT) {
        if (b.pass == kVramPass && b.host[mat]) return;
        W = b.at[mat];
        tile0 = tile_local;
    }
    frag += slot * b.frag_stride;
    scale += slot * b.scale_stride;
    y += slot * b.y_stride;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
    i8::tile_sums<F, NT, HI>(W, tile0, nsb, s0, s1, frag, scale, nkb, lane, acc);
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

template <class F, int NT, int KS, bool HI>
__global__ void __launch_bounds__(32 * KS)
    k_mmv_int8_host(int64_t n_out, int K, const uint4* __restrict__ frag, const float4* __restrict__ scale, int T,
                    float* __restrict__ y, MmvBatch b, int n_slots) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, c = lane & 3;
    const int nsb = K / 256, nkb = K / 32;
    const int64_t ctas_per_mat = (n_out / 8) / NT;
    const int count = b.count != nullptr ? *b.count : n_slots;
    __shared__ float red[KS][NT * 4][32];
    for (int slot = 0; slot < count; ++slot) {
        const int64_t mat = b.ids != nullptr ? b.ids[slot] : slot;
        if (!b.host[mat]) continue;
        const uint4* fr = frag + slot * b.frag_stride;
        const float4* sc = scale + slot * b.scale_stride;
        float* ys = y + slot * b.y_stride;
        for (int64_t cta = blockIdx.x; cta < ctas_per_mat; cta += gridDim.x) {
            const int64_t tile_local = cta * NT;
            float acc[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
            const int s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
            i8::tile_sums<F, NT, HI>(b.at[mat], tile_local, nsb, s0, s1, fr, sc, nkb, lane, acc);
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u) red[warp][j * 4 + u][lane] = acc[j][u];
            __syncthreads();
            if (warp == 0)
#pragma unroll
                for (int j = 0; j < NT; ++j)
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float v = red[0][j * 4 + u][lane];
                        for (int w = 1; w < KS; ++w) v += red[w][j * 4 + u][lane];
                        const int t = (u < 2) ? n : n + 8;
                        const int64_t row = (tile_local + j) * 8 + 2 * c + (u & 1);
                        if (t < T && row < n_out) ys[(int64_t)t * n_out + row] = v;
                    }
            __syncthreads();
        }
    }
}

// each warp runs its tiles against a, then against b while they are still in cache, so the weights stream from memory
// once
template <class F, int NT, int KS>
__global__ void __launch_bounds__(32 * KS)
    k_mmv_int8_pair(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint4* __restrict__ fa,
                    const float4* __restrict__ sa, int Ta, const uint4* __restrict__ fb, const float4* __restrict__ sb,
                    int Tb, float* __restrict__ ya, float* __restrict__ yb) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, c = lane & 3;
    const int nsb = K / 256, nkb = K / 32;
    const int64_t tile0 = (int64_t)blockIdx.x * NT;
    float acc[2][NT][4] = {};
    const int s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
    i8::tile_sums<F, NT, true>(W, tile0, nsb, s0, s1, fa, sa, nkb, lane, acc[0]);
    i8::tile_sums<F, NT, true>(W, tile0, nsb, s0, s1, fb, sb, nkb, lane, acc[1]);
    __shared__ float red[KS][2][NT * 4][32];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) red[warp][h][j * 4 + u][lane] = acc[h][j][u];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v = red[0][h][j * 4 + u][lane];
                for (int w = 1; w < KS; ++w) v += red[w][h][j * 4 + u][lane];
                const int t = (u < 2) ? n : n + 8;
                const int64_t row = (tile0 + j) * 8 + 2 * c + (u & 1);
                if (t < (h ? Tb : Ta) && row < n_out) (h ? yb : ya)[(int64_t)t * n_out + row] = v;
            }
}

template <class F, int NT, int KS>
__global__ void __launch_bounds__(32 * KS)
    k_mmv_int8_routed(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint4* __restrict__ frag,
                      const float4* __restrict__ scale, float* __restrict__ y, MmvBatch b, const int* __restrict__ ntok,
                      const int* __restrict__ tok) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, c = lane & 3;
    const int nsb = K / 256, nkb = K / 32;
    const int64_t ctas_per_mat = (n_out / 8) / NT;
    const int slot = (int)(blockIdx.x / ctas_per_mat);
    if (slot >= *b.count) return;
    const int64_t tile_local = (blockIdx.x % ctas_per_mat) * NT,
                  tile0 = (int64_t)b.ids[slot] * (n_out / 8) + tile_local;
    frag += slot * b.frag_stride;
    scale += slot * b.scale_stride;
    y += slot * b.y_stride;
    const int nt = ntok[slot], s0 = (nsb * warp) / KS, s1 = (nsb * (warp + 1)) / KS;
    __shared__ float red[KS][NT * 2][32];
    for (int g0 = 0; g0 < nt; g0 += 8) {
        const int tk = tok[slot * 16 + min(g0 + n, nt - 1)];
        float acc[NT][4] = {};
        i8::tile_sums_routed<F, NT>(W, tile0, nsb, s0, s1, frag, scale, nkb, lane, tk, acc);
        if (g0 > 0) __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 2; ++u) red[warp][j * 2 + u][lane] = acc[j][u];
        __syncthreads();
        if (warp == 0 && g0 + n < nt)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float v = red[0][j * 2 + u][lane];
                    for (int w = 1; w < KS; ++w) v += red[w][j * 2 + u][lane];
                    y[(int64_t)tk * n_out + (tile_local + j) * 8 + 2 * c + u] = v;
                }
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
    if (b.pass == kHostPass) {
        // 64 warps read host memory at a time: more of them crowd PCIe (RTX 4070 Ti, q4moe window of 9 with half the
        // experts in host memory: 2.92 ms at 64 warps, 4.05 at 128, 4.73 at 1024)
        const unsigned hg = 64 / KS;
        if (a.T > 8)
            k_mmv_int8_host<F, NT, KS, true><<<hg, 32 * KS, 0, st>>>(rows, K, a.frag, a.scale, a.T, y, b, n_slots);
        else
            k_mmv_int8_host<F, NT, KS, false><<<hg, 32 * KS, 0, st>>>(rows, K, a.frag, a.scale, a.T, y, b, n_slots);
    } else if (b.at != nullptr && a.T > 8)
        k_mmv_int8<F, NT, KS, true, true><<<grid, 32 * KS, 0, st>>>(W, rows, K, a.frag, a.scale, a.T, y, b);
    else if (b.at != nullptr)
        k_mmv_int8<F, NT, KS, false, true><<<grid, 32 * KS, 0, st>>>(W, rows, K, a.frag, a.scale, a.T, y, b);
    else if (a.T > 8)
        k_mmv_int8<F, NT, KS, true, false><<<grid, 32 * KS, 0, st>>>(W, rows, K, a.frag, a.scale, a.T, y, b);
    else
        k_mmv_int8<F, NT, KS, false, false><<<grid, 32 * KS, 0, st>>>(W, rows, K, a.frag, a.scale, a.T, y, b);
    check("int8");
}

template <class F>
void mmv_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
              cudaStream_t st) {
    // the experts of a window of up to 8 tokens: a tile a warp (more blocks for the few rows each expert has);
    // otherwise two
    if (n_slots > 1 && a.T <= 8) {
        if (K < 1024)
            launch_int8<F, 1, 1>(W, rows, K, a, y, b, n_slots, st);
        else
            launch_int8<F, 1, 4>(W, rows, K, a, y, b, n_slots, st);
    } else if (K < 1024) {
        launch_int8<F, 2, 1>(W, rows, K, a, y, b, n_slots, st);
    } else {
        launch_int8<F, 2, 4>(W, rows, K, a, y, b, n_slots, st);
    }
}

// a tile a warp (more blocks for the few tokens each slot has); the warps split K as mmv_int8 does
template <class F>
void mmv_int8_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     const int* ntok, const int* tok, cudaStream_t st) {
    if (rows % 8 != 0 || K % 256 != 0 || a.K != K || b.ids == nullptr || b.count == nullptr)
        throw std::runtime_error("mmv routed: rows a multiple of 8, K of 256, slot ids and a count");
    const unsigned grid = (unsigned)(rows / 8 * n_slots);
    if (K < 1024)
        k_mmv_int8_routed<F, 1, 1><<<grid, 32, 0, st>>>(W, rows, K, a.frag, a.scale, y, b, ntok, tok);
    else
        k_mmv_int8_routed<F, 1, 4><<<grid, 128, 0, st>>>(W, rows, K, a.frag, a.scale, y, b, ntok, tok);
    check("int8 routed");
}

void mmv_iq4nl_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                      const int* ntok, const int* tok, cudaStream_t st) {
    mmv_int8_routed<Iq4NlFmt>(W, rows, K, a, y, b, n_slots, ntok, tok, st);
}

void mmv_iq4xs_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                      const int* ntok, const int* tok, cudaStream_t st) {
    mmv_int8_routed<Iq4Fmt>(W, rows, K, a, y, b, n_slots, ntok, tok, st);
}

uint64_t tiled_iq4nl_bytes(int64_t n_out, int K) {
    return (uint64_t)((n_out + 7) / 8) * (K / 256) * Iq4NlFmt::kTile;
}

void tile_iq4nl(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st) {
    if (K % 256 != 0) throw std::runtime_error("tile_iq4nl: K must be a multiple of 256");
    k_tile_iq4nl<<<dim3((unsigned)((n_out + 7) / 8), (unsigned)(K / 256)), 32, 0, st>>>(src, n_out, K / 256, dst);
    check("tile");
}

void mmv_iq4nl(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st) {
    mmv_iq4nl_batch(W, n_out, K, a, y, MmvBatch{}, 1, st);
}

void mmv_iq4nl_batch(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     cudaStream_t st) {
    mmv_int8<Iq4NlFmt>(W, rows, K, a, y, b, n_slots, st);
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

template <class F>
void mmv_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
              cudaStream_t st) {
    constexpr int NT = 2;
    if (n_out % (8 * NT) != 0 || K % 256 != 0 || a.K != K || b.K != K || a.T != 16 || b.T < 1 || b.T > 16)
        throw std::runtime_error("mmv pair: rows a multiple of 16, K of 256, 16 tokens in a and 1 to 16 in b");
    const unsigned grid = (unsigned)(n_out / 8 / NT);
    if (K < 1024)
        k_mmv_int8_pair<F, NT, 1><<<grid, 32, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, b.frag, b.scale, b.T, ya, yb);
    else
        k_mmv_int8_pair<F, NT, 4>
            <<<grid, 128, 0, st>>>(W, n_out, K, a.frag, a.scale, a.T, b.frag, b.scale, b.T, ya, yb);
    check("int8 pair");
}

void mmv_q8_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                 cudaStream_t st) {
    mmv_pair<Q8Fmt>(W, n_out, K, a, b, ya, yb, st);
}

void mmv_iq4nl_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                    cudaStream_t st) {
    mmv_pair<Iq4NlFmt>(W, n_out, K, a, b, ya, yb, st);
}

}  // namespace q4
