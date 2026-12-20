#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cfloat>
#include <cub/block/block_scan.cuh>
#include <stdexcept>

#include "c12.cuh"
#include "geo.hpp"
#include "kern.cuh"

namespace m5 {

using namespace geo;

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/// sum of v over the block (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ float block_sum(float v) {
    __shared__ float part[32];
    __syncthreads();
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) part[w] = v;
    __syncthreads();
    v = l < nw ? part[l] : 0.f;
    return warp_sum(v);
}

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + __expf(-x));
}
__device__ __forceinline__ float bf(uint16_t h) {
    return __uint_as_float(uint32_t(h) << 16);
}
__device__ __forceinline__ float pow2(int e) {
    return __uint_as_float(uint32_t(e + 127) << 23);
}
__device__ __forceinline__ float e8m0(uint8_t e) {
    return __uint_as_float(e ? uint32_t(e) << 23 : 0x00400000u);
}
__device__ __forceinline__ float sqrelu1(float v) {
    v = CLAMP * tanhf(v / CLAMP);
    return v > 0.f ? v * v : 0.f;
}

__device__ __forceinline__ float2 fp8x2(uint16_t c) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(c, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

__device__ __forceinline__ float fp8(uint8_t c) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

/// the upward power-of-two scale that maps amax onto E4M3's 448
__device__ __forceinline__ float ue8m0(float amax) {
    float s = amax / 448.f;
    return __uint_as_float((__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

// eight BF16 weights (four pairs, the first in the low half) times columns 8i .. 8i+7 of each token, into acc
template <int T>
__device__ __forceinline__ void dot8(const uint32_t (&u)[4], const float* __restrict__ x, int xs, int i,
                                     float (&acc)[T]) {
    float f[8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        f[2 * j] = __uint_as_float(u[j] << 16), f[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* xp = reinterpret_cast<const float4*>(x + size_t(t) * xs + i * 8);
        float4 a = __ldg(xp), b = __ldg(xp + 1);
        acc[t] += f[0] * a.x + f[1] * a.y + f[2] * a.z + f[3] * a.w + f[4] * b.x + f[5] * b.y + f[6] * b.z + f[7] * b.w;
    }
}

template <int T>
__device__ __forceinline__ void store_rows(float (&acc)[T], float* __restrict__ y, int ys, int row, int lane) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) y[size_t(t) * ys + row] = v;
    }
}

template <int T>
__global__ void mv_bf16(const uint16_t* __restrict__ W, int rows, int cols, const float* __restrict__ x, int xs,
                        float* __restrict__ y, int ys) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4* w = reinterpret_cast<const uint4*>(W + size_t(row) * cols);
    float acc[T] = {};
    for (int i = lane; i < cols / 8; i += 32) {
        uint4 q = __ldg(w + i);
        const uint32_t u[4] = {q.x, q.y, q.z, q.w};
        dot8<T>(u, x, xs, i, acc);
    }
    store_rows<T>(acc, y, ys, row, lane);
}

// the same sums as mv_bf16, in the same order, from the 12.5-bit planes: a warp step is one block of 256 (its table
// read once for the warp)
template <int T>
__global__ void mv_c12(const uint8_t* __restrict__ P, int rows, int cols, const float* __restrict__ x, int xs,
                       float* __restrict__ y, int ys) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint64_t n = uint64_t(rows) * cols;
    const uint2* b = reinterpret_cast<const uint2*>(P + uint64_t(row) * cols);
    const uint32_t* nb = reinterpret_cast<const uint32_t*>(P + n + uint64_t(row) * cols / 2);
    const uint4* tb = reinterpret_cast<const uint4*>(P + n + n / 2 + uint64_t(row) * cols / 16);
    float acc[T] = {};
    for (int i = lane; i < cols / 8; i += 32) {
        uint32_t u[4];
        c12_decode8(__ldg(b + i), __ldg(nb + i), __ldg(tb + (i >> 5)), u);
        dot8<T>(u, x, xs, i, acc);
    }
    store_rows<T>(acc, y, ys, row, lane);
}

// a 16-weight piece of each row: decoded to fp32 (FP8 times its power-of-two scale, or int8 times its fp32 scale)
__device__ __forceinline__ void fp8_piece(const uint8_t* __restrict__ W, const int8_t* __restrict__ S, int cols,
                                          int row, int i, float (&f)[16]) {
    uint4 q = __ldg(reinterpret_cast<const uint4*>(W + size_t(row) * cols) + i);
    float sc = pow2(S[size_t(row) * (cols / 32) + (i >> 1)]);
    const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 lo = fp8x2(uint16_t(u[j] & 0xffff)), hi = fp8x2(uint16_t(u[j] >> 16));
        f[4 * j] = lo.x * sc, f[4 * j + 1] = lo.y * sc, f[4 * j + 2] = hi.x * sc, f[4 * j + 3] = hi.y * sc;
    }
}

__device__ __forceinline__ void q8_piece(const int8_t* __restrict__ W, const float* __restrict__ S, int cols, int row,
                                         int i, float (&f)[16]) {
    uint4 q = __ldg(reinterpret_cast<const uint4*>(W + size_t(row) * cols) + i);
    float sc = __ldg(S + size_t(row) * (cols / 32) + (i >> 1));
    const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int b = 0; b < 4; ++b) f[4 * j + b] = float(int8_t(u[j] >> (8 * b))) * sc;
}

// RW rows a warp, each token's 16 inputs loaded once for all of them (many tokens: the inputs, not the weights, would
// fill the caches' bandwidth); each row's sums in the same order whatever RW and T
template <int T, int RW, class Piece>
__device__ __forceinline__ void mv16(Piece piece, int rows, int cols, const float* __restrict__ x, int xs,
                                     float* __restrict__ y, int ys) {
    int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * RW, lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    float acc[RW][T] = {};
    for (int i = lane; i < cols / 16; i += 32) {
        float f[RW][16];
#pragma unroll
        for (int r = 0; r < RW; ++r)
            if (row0 + r < rows) piece(row0 + r, i, f[r]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + size_t(t) * xs + i * 16);
            float4 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = __ldg(xp + j);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    a += f[r][4 * j] * v[j].x + f[r][4 * j + 1] * v[j].y + f[r][4 * j + 2] * v[j].z +
                         f[r][4 * j + 3] * v[j].w;
                acc[r][t] += a;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r)
        if (row0 + r < rows) store_rows<T>(acc[r], y, ys, row0 + r, lane);
}

template <int T, int RW>
__global__ void mv_fp8(const uint8_t* __restrict__ W, const int8_t* __restrict__ S, int rows, int cols,
                       const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    mv16<T, RW>([&](int row, int i, float (&f)[16]) { fp8_piece(W, S, cols, row, i, f); }, rows, cols, x, xs, y, ys);
}

__device__ __forceinline__ void q4_piece(const uint8_t* __restrict__ W, const float* __restrict__ S, int cols, int row,
                                         int i, float (&f)[16]) {
    uint2 q = __ldg(reinterpret_cast<const uint2*>(W + size_t(row) * (cols / 2)) + i);
    float sc = __ldg(S + size_t(row) * (cols / 32) + (i >> 1));
    const uint32_t u[2] = {q.x, q.y};
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int b = 0; b < 8; ++b) f[8 * j + b] = float(int((u[j] >> (4 * b)) & 15) - 8) * sc;
}

template <int T, int RW>
__global__ void mv_q4(const uint8_t* __restrict__ W, const float* __restrict__ S, int rows, int cols,
                      const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    mv16<T, RW>([&](int row, int i, float (&f)[16]) { q4_piece(W, S, cols, row, i, f); }, rows, cols, x, xs, y, ys);
}

template <int T, int RW>
__global__ void mv_q8(const int8_t* __restrict__ W, const float* __restrict__ S, int rows, int cols,
                      const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    mv16<T, RW>([&](int row, int i, float (&f)[16]) { q8_piece(W, S, cols, row, i, f); }, rows, cols, x, xs, y, ys);
}

// int8 codes with a scale per 32: the scale among (1 - k / 100) max / 127, k 0..Q8_STEPS (the largest clipped below
// 1) with the least squared error over the 32 (the first of equals); the sums in xor-butterfly order, products and
// differences rounded alone, so the host reference repeats it bit for bit
__global__ void k_to_q8(const uint16_t* w, int8_t* q, float* sc, int64_t blocks) {
    int64_t b = int64_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    const float v = bf(w[b * 32 + lane]), m = warp_max(fabsf(v));
    float best = __fdiv_rn(m, 127.f), err = INFINITY;
    for (int k = 0; m > 0.f && k <= Q8_STEPS; ++k) {
        const float s = __fmul_rn(__fdiv_rn(m, 127.f), __fsub_rn(1.f, __fmul_rn(0.01f, float(k))));
        const float c = fminf(fmaxf(rintf(__fdiv_rn(v, s)), -127.f), 127.f), d = __fsub_rn(v, __fmul_rn(c, s));
        float e = __fmul_rn(d, d);
        for (int o = 16; o; o >>= 1) e = __fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, o));
        if (e < err) err = e, best = s;
    }
    q[b * 32 + lane] = int8_t(m > 0.f ? fminf(fmaxf(rintf(__fdiv_rn(v, best)), -127.f), 127.f) : 0.f);
    if (lane == 0) sc[b] = best;
}

template <int T>
void mv_t(const Mat& m, const float* x, int xs, float* y, int ys, cudaStream_t st) {
    int blocks = (m.rows + 7) / 8;
    if (m.fmt == Fmt::BF16)
        mv_bf16<T><<<blocks, 256, 0, st>>>(static_cast<const uint16_t*>(m.w), m.rows, m.cols, x, xs, y, ys);
    else if (m.fmt == Fmt::C12)
        mv_c12<T><<<blocks, 256, 0, st>>>(static_cast<const uint8_t*>(m.w), m.rows, m.cols, x, xs, y, ys);
    else {
        // one-byte weights: past one token, four rows a warp share each input load
        constexpr int RW = T == 1 ? 1 : 4;
        const int b8 = (m.rows + 8 * RW - 1) / (8 * RW);
        if (m.fmt == Fmt::FP8)
            mv_fp8<T, RW><<<b8, 256, 0, st>>>(static_cast<const uint8_t*>(m.w), m.s, m.rows, m.cols, x, xs, y, ys);
        else if (m.fmt == Fmt::Q4)
            mv_q4<T, RW><<<b8, 256, 0, st>>>(static_cast<const uint8_t*>(m.w), m.f, m.rows, m.cols, x, xs, y, ys);
        else
            mv_q8<T, RW><<<b8, 256, 0, st>>>(static_cast<const int8_t*>(m.w), m.f, m.rows, m.cols, x, xs, y, ys);
    }
}

__global__ void k_embed(const uint16_t* emb, float* R) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float v = bf(emb[size_t(t) * E + i]);
        for (int k = 0; k < WR; ++k) R[(size_t(t) * WR + k) * E + i] = v;
    }
}

__global__ void k_image_rows(const float* rows, const int* pos, uint16_t* emb) {
    const int i = blockIdx.x;
    for (int j = threadIdx.x; j < E; j += blockDim.x)
        emb[size_t(pos[i]) * E + j] = __bfloat16_as_ushort(__float2bfloat16_rn(rows[size_t(i) * E + j]));
}

__global__ void k_read_rms(const float* R, const float* l, const float* w, float* out) {
    int t = blockIdx.x;
    float g0 = sigm(l[0]), g1 = sigm(l[1]), g2 = sigm(l[2]);
    const float* r = R + size_t(t) * WR * E;
    float v[E / 256], ss = 0.f;
#pragma unroll
    for (int j = 0; j < E / 256; ++j) {
        int i = threadIdx.x + j * 256;
        v[j] = g0 * r[i] + g1 * r[E + i] + g2 * r[2 * E + i];
        ss += v[j] * v[j];
    }
    float inv = rsqrtf(block_sum(ss) / E + EPS);
#pragma unroll
    for (int j = 0; j < E / 256; ++j) {
        int i = threadIdx.x + j * 256;
        out[size_t(t) * E + i] = v[j] * inv * w[i];
    }
}

__global__ void k_write(float* R, const float* u, const float* wl, const float* rl, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int t = idx / E, i = idx % E;
    float x = u[idx];
    for (int k = 0; k < WR; ++k) {
        float g = 1.f - MAXF * sigm(-rl[k]), a = 2.f * sigm(wl[k]);
        float* r = R + (size_t(t) * WR + k) * E + i;
        *r = g * *r + a * x;
    }
}

__global__ void k_rms(const float* x, int xs, const float* w, float* y, int ys, int n, float eps) {
    int t = blockIdx.x, g = blockIdx.y;
    const float* xr = x + size_t(t) * xs + size_t(g) * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    float inv = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[size_t(t) * ys + size_t(g) * n + i] = xr[i] * inv * w[g * n + i];
}

__global__ void k_layernorm(const float* x, int xs, const float* w, const float* b, float* y, int ys, int n,
                            float eps) {
    int t = blockIdx.x;
    const float* xr = x + size_t(t) * xs;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    float mean = block_sum(s) / n, v = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    float inv = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[size_t(t) * ys + i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void k_sqrelu(float* x, int xs, int n, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float* p = x + size_t(idx / n) * xs + idx % n;
    *p = sqrelu1(*p);
}

__global__ void k_add(float* y, int ys, const float* a, int as, int n, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    y[size_t(idx / n) * ys + idx % n] += a[size_t(idx / n) * as + idx % n];
}

// with snap: the history after each token but the last, [T - 1][3][GCONV] (a verification's accepted prefixes)
__global__ void k_gdp_conv(const float* proj, float* hist, const float* w, float* out, int T, float* snap) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCONV) return;
    float h0 = hist[c], h1 = hist[GCONV + c], h2 = hist[2 * GCONV + c];
    float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        float x = proj[size_t(t) * GPROJ + c];
        float s = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        out[size_t(t) * GCONV + c] = s * sigm(s);
        h0 = h1, h1 = h2, h2 = x;
        if (snap && t + 1 < T) {
            float* d = snap + size_t(t) * 3 * GCONV;
            d[c] = h0, d[GCONV + c] = h1, d[2 * GCONV + c] = h2;
        }
    }
    hist[c] = h0, hist[GCONV + c] = h1, hist[2 * GCONV + c] = h2;
}

// one block per value head; thread (ig, j) keeps S[ig * 32 .. ig * 32 + 31][j] in registers; with snap: the state
// after each token but the last, [T - 1][GH][GK][GV]
__global__ void __launch_bounds__(256) k_gdp_step(const float* conv, const float* proj, const float* a_log,
                                                  const float* dt_bias, float* S, float* o, int T, float* snap) {
    int h = blockIdx.x, tid = threadIdx.x, j = tid & 63, ig = tid >> 6, w = tid >> 5, lane = tid & 31;
    __shared__ float q[2][GK], k[2][NHH][GK], v[2][NHH][GV], red[4][GV], gb[2][1 + NHH];
    float* Sh = S + size_t(h) * GK * GV;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = Sh[(ig * 32 + r) * GV + j];
    float aneg = -__expf(a_log[h]), dtb = dt_bias[h];
    // a token's inputs fetched into registers a token ahead (warp 0 the query, 1-3 the keys, 4-6 the values, 7 the
    // gates), then normalized into the other buffer
    float fx[4] = {}, fv[2] = {}, fg = 0.f;
    auto fetch = [&](int t) {
        const float* c = conv + size_t(t) * GCONV;
        const float* p = proj + size_t(t) * GPROJ + GCONV + GO;
        if (w < 4) {
            const float* src = w == 0 ? c + h * GK : c + GQ + (h * NHH + w - 1) * GK;
#pragma unroll
            for (int i = 0; i < 4; ++i) fx[i] = src[lane + 32 * i];
        } else if (w < 7) {
#pragma unroll
            for (int i = 0; i < 2; ++i) fv[i] = c[GQ + GKD + (h * NHH + w - 4) * GV + lane + 32 * i];
        } else if (lane <= NHH) {
            fg = lane == 0 ? p[GH * NHH + h] : p[h * NHH + lane - 1];
        }
    };
    auto put = [&](int b) {
        if (w < 4) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += fx[i] * fx[i];
            float inv = rsqrtf(warp_sum(ss) + IEPS) * (w == 0 ? rsqrtf(float(GK)) : 1.f);
            float* dst = w == 0 ? q[b] : k[b][w - 1];
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = fx[i] * inv;
        } else if (w < 7) {
#pragma unroll
            for (int i = 0; i < 2; ++i) v[b][w - 4][lane + 32 * i] = fv[i];
        } else if (lane <= NHH) {
            if (lane == 0) {
                float d = fg + dtb;
                float sp = d > 20.f ? d : log1pf(__expf(d));
                gb[b][0] = __expf(aneg * sp);
            } else {
                gb[b][lane] = sigm(fg);
            }
        }
    };
    fetch(0);
    put(0);
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        const int b = t & 1;
        if (t + 1 < T) fetch(t + 1);
        float g = gb[b][0];
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] *= g;
        for (int u = 0; u < NHH; ++u) {
            float part = 0.f;
#pragma unroll
            for (int r = 0; r < 32; ++r) part += s[r] * k[b][u][ig * 32 + r];
            red[ig][j] = part;
            __syncthreads();
            float pred = red[0][j] + red[1][j] + red[2][j] + red[3][j];
            float diff = gb[b][1 + u] * (v[b][u][j] - pred);
#pragma unroll
            for (int r = 0; r < 32; ++r) s[r] += k[b][u][ig * 32 + r] * diff;
            __syncthreads();
        }
        float part = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) part += s[r] * q[b][ig * 32 + r];
        red[ig][j] = part;
        __syncthreads();
        if (ig == 0) o[size_t(t) * GO + h * GV + j] = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        if (snap && t + 1 < T) {
            float* d = snap + (size_t(t) * GH + h) * GK * GV;
#pragma unroll
            for (int r = 0; r < 32; ++r) d[(ig * 32 + r) * GV + j] = s[r];
        }
        if (t + 1 < T) put(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) Sh[(ig * 32 + r) * GV + j] = s[r];
}

__global__ void k_gdp_gate_norm(const float* o, const float* proj, const float* w, float* y) {
    int t = blockIdx.x, g = blockIdx.y, i = threadIdx.x, idx = g * GV + i;
    float z = proj[size_t(t) * GPROJ + GCONV + idx];
    float x = o[size_t(t) * GO + idx] * z * sigm(z);
    float inv = rsqrtf(block_sum(x * x) / GV + EPS);
    y[size_t(t) * GO + idx] = x * inv * w[idx];
}

// warp-wide E4M3 rounding of 128 values (4 per lane) with an upward power-of-two scale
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

__global__ void __launch_bounds__(512) k_route(const float* logits, int ls, const float* bias, int* ids, float* wts) {
    int t = blockIdx.x, e = threadIdx.x, w = e >> 5, lane = e & 31;
    float lg = logits[size_t(t) * ls + e];
    float sc = sigm(lg) + bias[e];
    __shared__ float pv[16];
    __shared__ int pi[16], chosen[K];
    for (int r = 0; r < K; ++r) {
        float v = sc;
        int i = e;
        for (int o = 16; o; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
        }
        if (lane == 0) pv[w] = v, pi[w] = i;
        __syncthreads();
        if (e == 0) {
            float bv = pv[0];
            int bi = pi[0];
            for (int x = 1; x < 16; ++x)
                if (pv[x] > bv || (pv[x] == bv && pi[x] < bi)) bv = pv[x], bi = pi[x];
            chosen[r] = bi;
        }
        __syncthreads();
        if (e == chosen[r]) sc = -FLT_MAX;
        __syncthreads();
    }
    if (e == 0) {
        float l[K], mx = -FLT_MAX, z = 0.f;
        for (int r = 0; r < K; ++r) {
            float x = logits[size_t(t) * ls + chosen[r]];
            l[r] = x >= 0.f ? -log1pf(__expf(-x)) : x - log1pf(__expf(x));
            mx = fmaxf(mx, l[r]);
        }
        for (int r = 0; r < K; ++r) l[r] = __expf(l[r] - mx), z += l[r];
        for (int r = 0; r < K; ++r) ids[t * K + r] = chosen[r], wts[t * K + r] = RSCALE * l[r] / z;
    }
}

// E2M1 values by code; the conversion intrinsic is integer emulation on this card (about 16 instructions a weight in
// the expert kernels, which were bound by it), a 16-entry table in shared memory is one conflict-free load a code
__constant__ float kFp4[16] = {0.f,  .5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                               -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// x: 32 values, 16-byte aligned (read four at a time)
__device__ __forceinline__ float fp4_dot32(uint4 q, const float* x, const float* lut) {
    const uint32_t u[4] = {q.x, q.y, q.z, q.w};
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 lo = x4[2 * j], hi = x4[2 * j + 1];
        const float xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t c = (u[j] >> (8 * b)) & 255u;
            a += lut[c & 15u] * xv[2 * b] + lut[c >> 4] * xv[2 * b + 1];
        }
    }
    return a;
}

// A routed expert for a few tokens: its input in shared memory, each 32-value piece 36 floats apart (16-byte aligned;
// the eight lanes of a quarter-warp reading different pieces fall in different banks).
constexpr int UP_ROWS = 32, DN_ROWS = 8;

// w1 rows: 8 lanes a row (3 of its 24 pieces each), 4 rows a warp, UP_ROWS rows a block
__global__ void __launch_bounds__(256) k_expert_up(const uint8_t* const* slots, const float* lat, int ls, float* h) {
    int p = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane >> 3, q = lane & 7;
    const uint8_t* e = slots[p];
    if (!e) return;  // computed elsewhere (on the CPU)
    __shared__ alignas(16) float x[LAT / 32 * 36];
    __shared__ float lut[16];
    if (tid < 16) lut[tid] = kFp4[tid];
    for (int i = tid; i < LAT; i += 256) x[i / 32 * 36 + i % 32] = lat[size_t(p / K) * ls + i];
    __syncthreads();
#pragma unroll
    for (int it = 0; it < UP_ROWS / 32; ++it) {
        int row = blockIdx.y * UP_ROWS + it * 32 + warp * 4 + sub;
        const uint8_t* codes = e + size_t(row) * (LAT / 2);
        const uint8_t* sc = e + W1B + size_t(row) * (LAT / 32);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int piece = q + 8 * j;
            uint4 w = __ldg(reinterpret_cast<const uint4*>(codes + piece * 16));
            a += fp4_dot32(w, x + piece * 36, lut) * e8m0(__ldg(sc + piece));
        }
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        if (q == 0) h[size_t(p) * FE + row] = sqrelu1(a);
    }
}

// w2 rows: a warp a row (4 of its 128 pieces a lane), DN_ROWS rows a block
__global__ void __launch_bounds__(256) k_expert_down(const uint8_t* const* slots, const float* h, float* y) {
    int p = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (!slots[p]) return;
    const uint8_t* e = slots[p] + W1B + S1B;
    __shared__ alignas(16) float x[FE / 32 * 36];
    __shared__ float lut[16];
    if (tid < 16) lut[tid] = kFp4[tid];
    for (int i = tid; i < FE; i += 256) x[i / 32 * 36 + i % 32] = h[size_t(p) * FE + i];
    __syncthreads();
#pragma unroll
    for (int it = 0; it < DN_ROWS / 8; ++it) {
        int row = blockIdx.y * DN_ROWS + it * 8 + warp;
        const uint8_t* codes = e + size_t(row) * (FE / 2);
        const uint8_t* sc = e + W2B + size_t(row) * (FE / 32);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int piece = lane + 32 * j;
            uint4 w = __ldg(reinterpret_cast<const uint4*>(codes + piece * 16));
            a += fp4_dot32(w, x + piece * 36, lut) * e8m0(__ldg(sc + piece));
        }
        a = warp_sum(a);
        if (lane == 0) y[size_t(p) * LAT + row] = a;
    }
}

// a pair the CPU computed (cpu[p] >= 0) reads its row from the CPU's outputs in pinned host memory, in place
__global__ void k_moe_sum(const float* y, const int* cpu, const float* ycpu, const float* wts, float* acc) {
    int t = blockIdx.x;
    for (int d = threadIdx.x; d < LAT; d += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) {
            const int p = t * K + k, c = cpu ? cpu[p] : -1;
            s += wts[p] * (c >= 0 ? ycpu[size_t(c) * LAT + d] : y[size_t(p) * LAT + d]);
        }
        acc[size_t(t) * LAT + d] = s;
    }
}

__global__ void k_to_fp8(const uint16_t* w, const float* qs, uint8_t* out, int8_t* se, int64_t n, int cols) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t r = idx / cols;
    int c = int(idx % cols);
    float s = qs[r * (cols / 32) + c / 32];
    out[idx] = to_e4m3(bf(w[idx]) / s);
    if (c % 32 == 0) se[r * (cols / 32) + c / 32] = int8_t(int((__float_as_uint(s) >> 23) & 255) - 127);
}

__global__ void k_bf16_to_f32(const uint16_t* x, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf(x[i]);
}

// a row's largest value (the lowest index of equals) and the sum of every value's exp relative to it, in two stages:
// TOP_PARTS blocks a slice each, then one block over their results in a fixed order (the same token as one pass)
constexpr int TOP_PARTS = 64;
__device__ float g_top_v[TOP_PARTS], g_top_s[TOP_PARTS];
__device__ int g_top_i[TOP_PARTS];

__device__ __forceinline__ void best_of(float& bv, int& bi, float v2, int i2) {
    if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
}

__global__ void __launch_bounds__(1024) k_top_parts(const float* x, int n) {
    const int per = (n + TOP_PARTS - 1) / TOP_PARTS, lo = blockIdx.x * per, hi = min(n, lo + per);
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) best_of(bv, bi, x[i], i);
    __shared__ float pv[32], ps[32];
    __shared__ int pi[32];
    for (int o = 16; o; o >>= 1)
        best_of(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    if ((threadIdx.x & 31) == 0) pv[threadIdx.x >> 5] = bv, pi[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = pv[threadIdx.x], bi = pi[threadIdx.x];
        for (int o = 16; o; o >>= 1)
            best_of(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
        if (threadIdx.x == 0) pv[0] = bv, pi[0] = bi;
    }
    __syncthreads();
    const float m = pv[0];
    float s = 0.f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) s += __expf(x[i] - m);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) ps[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < 32; ++w) t += ps[w];
        g_top_v[blockIdx.x] = m, g_top_i[blockIdx.x] = pi[0], g_top_s[blockIdx.x] = t;
    }
}

// the parts in order: the largest value's index, and with p its probability (1 / the row's sum of exp relative to it)
__global__ void k_top_join(int* out, float* p) {
    if (threadIdx.x != 0) return;
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int k = 0; k < TOP_PARTS; ++k) best_of(bv, bi, g_top_v[k], g_top_i[k]);
    *out = bi;
    if (p) {
        float s = 0.f;
        for (int k = 0; k < TOP_PARTS; ++k) s += g_top_s[k] * __expf(g_top_v[k] - bv);
        *p = 1.f / s;
    }
}

int blocks(int64_t n, int b) {
    return int((n + b - 1) / b);
}

}  // namespace

void mv(const Mat& m, const float* x, int xs, float* y, int ys, int T, cudaStream_t st) {
    if (m.cols % 256 != 0 || xs % 4 != 0) throw std::runtime_error("mv: columns must be a multiple of 256");
    for (int t0 = 0; t0 < T; t0 += MV_T) {
        int n = T - t0 < MV_T ? T - t0 : MV_T;
        const float* xp = x + size_t(t0) * xs;
        float* yp = y + size_t(t0) * ys;
        switch (n) {
            case 1:
                mv_t<1>(m, xp, xs, yp, ys, st);
                break;
            case 2:
                mv_t<2>(m, xp, xs, yp, ys, st);
                break;
            case 3:
                mv_t<3>(m, xp, xs, yp, ys, st);
                break;
            case 4:
                mv_t<4>(m, xp, xs, yp, ys, st);
                break;
            case 5:
                mv_t<5>(m, xp, xs, yp, ys, st);
                break;
            case 6:
                mv_t<6>(m, xp, xs, yp, ys, st);
                break;
            case 7:
                mv_t<7>(m, xp, xs, yp, ys, st);
                break;
            default:
                mv_t<8>(m, xp, xs, yp, ys, st);
                break;
        }
    }
}

void drop_rows(float* rows, int n, int skip, int width, cudaStream_t st) {
    if (skip < 0 || skip > n) throw std::runtime_error("drop_rows: skip out of range");
    // in pieces of `skip` rows, which do not overlap the rows they move over
    for (int k = skip; skip > 0 && k < n; k += skip) {
        const int m = std::min(skip, n - k);
        if (cudaMemcpyAsync(rows + uint64_t(k - skip) * width, rows + uint64_t(k) * width, uint64_t(m) * width * 4,
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess)
            throw std::runtime_error("drop_rows: copy failed");
    }
}

__global__ void k_card_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, float* wts,
                             int n) {
    const int p = threadIdx.x;
    if (p >= n) return;
    const uint8_t* s = table[ids[p]];
    slots[p] = s;
    cpu[p] = -1;
    if (!s) wts[p] = 0.f;
}

void card_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, float* wts, int n,
                cudaStream_t st) {
    k_card_pairs<<<1, 32, 0, st>>>(ids, table, slots, cpu, wts, n);
}

// pinned host memory written by the GPU: the writes before it seen by the host before the flag
__device__ __forceinline__ void store_release_sys(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned load_acquire_sys(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

constexpr int LOOKUP_THREADS = 64;

__global__ void k_lookup_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, int* nmiss,
                               int* ids_h, const float* lat, int ls, float* lat_h, unsigned* bell, const unsigned* seq,
                               int P, int T) {
    __shared__ int miss[LOOKUP_THREADS];
    const int p = threadIdx.x;
    int m = 0;
    if (p < P) {
        const int id = ids[p];
        const uint8_t* s = table[id];
        m = s == nullptr;
        slots[p] = s;
        ids_h[p] = id;
    }
    miss[p] = m;
    __syncthreads();
    if (p < P) {
        int c = 0;
        for (int q = 0; q < p; ++q) c += miss[q];
        cpu[p] = m ? c : -1;
        if (p == P - 1) *nmiss = c + m;
    }
    for (int i = p; i < T * LAT; i += LOOKUP_THREADS) lat_h[i] = lat[uint64_t(i / LAT) * ls + i % LAT];
    __threadfence_system();
    __syncthreads();
    if (p == 0) store_release_sys(bell, *seq);
}

__global__ void k_wait_host(const unsigned* done, const unsigned* seq, const int* nmiss, unsigned long long* waited) {
    if (*nmiss == 0) return;
    const unsigned want = *seq;
    const unsigned long long t0 = global_ns();
    while (load_acquire_sys(done) != want) __nanosleep(200);
    *waited += global_ns() - t0;
}

void lookup_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, int* nmiss, int* ids_h,
                  const float* lat, int ls, float* lat_h, unsigned* bell, const unsigned* seq, int T, cudaStream_t st) {
    if (T * K > LOOKUP_THREADS) throw std::runtime_error("lookup_pairs: more pairs than one block takes");
    k_lookup_pairs<<<1, LOOKUP_THREADS, 0, st>>>(ids, table, slots, cpu, nmiss, ids_h, lat, ls, lat_h, bell, seq, T * K,
                                                 T);
}

void wait_host(const unsigned* done, const unsigned* seq, const int* nmiss, unsigned long long* waited,
               cudaStream_t st) {
    k_wait_host<<<1, 1, 0, st>>>(done, seq, nmiss, waited);
}

void image_rows(const float* rows, const int* pos, int n, uint16_t* emb, cudaStream_t st) {
    if (n > 0) k_image_rows<<<n, 256, 0, st>>>(rows, pos, emb);
}
void embed(const uint16_t* emb, int T, float* R, cudaStream_t st) {
    k_embed<<<T, 256, 0, st>>>(emb, R);
}
void read_rms(const float* R, const float* l, const float* w, float* out, int T, cudaStream_t st) {
    k_read_rms<<<T, 256, 0, st>>>(R, l, w, out);
}
void write(float* R, const float* u, const float* wl, const float* rl, int T, cudaStream_t st) {
    k_write<<<blocks(int64_t(T) * E, 256), 256, 0, st>>>(R, u, wl, rl, T * E);
}
void rms(const float* x, int xs, const float* w, float* y, int ys, int n, int groups, int T, float eps,
         cudaStream_t st) {
    k_rms<<<dim3(T, groups), n >= 256 ? 256 : 64, 0, st>>>(x, xs, w, y, ys, n, eps);
}
void layernorm(const float* x, int xs, const float* w, const float* b, float* y, int ys, int n, int T, float eps,
               cudaStream_t st) {
    k_layernorm<<<T, 256, 0, st>>>(x, xs, w, b, y, ys, n, eps);
}
void sqrelu(float* x, int xs, int n, int T, cudaStream_t st) {
    k_sqrelu<<<blocks(int64_t(T) * n, 256), 256, 0, st>>>(x, xs, n, T * n);
}
void add(float* y, int ys, const float* a, int as, int n, int T, cudaStream_t st) {
    k_add<<<blocks(int64_t(T) * n, 256), 256, 0, st>>>(y, ys, a, as, n, T * n);
}
void gdp_conv(const float* proj, float* hist, const float* w, float* out, int T, cudaStream_t st, float* snap) {
    k_gdp_conv<<<blocks(GCONV, 256), 256, 0, st>>>(proj, hist, w, out, T, snap);
}
void gdp_step(const float* conv, const float* proj, const float* a_log, const float* dt_bias, float* S, float* o, int T,
              cudaStream_t st, float* snap) {
    k_gdp_step<<<GH, 256, 0, st>>>(conv, proj, a_log, dt_bias, S, o, T, snap);
}
void gdp_gate_norm(const float* o, const float* proj, const float* w, float* y, int T, cudaStream_t st) {
    k_gdp_gate_norm<<<dim3(T, GH), GV, 0, st>>>(o, proj, w, y);
}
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
__global__ void k_set_int(int* p, int v) {
    *p = v;
}
void set_int(int* p, int v, cudaStream_t st) {
    k_set_int<<<1, 1, 0, st>>>(p, v);
}
void route(const float* logits, int ls, const float* bias, int* ids, float* wts, int T, cudaStream_t st) {
    k_route<<<T, NE, 0, st>>>(logits, ls, bias, ids, wts);
}
void expert_up(const uint8_t* const* slots, const float* lat, int ls, float* h, int P, cudaStream_t st) {
    k_expert_up<<<dim3(P, FE / UP_ROWS), 256, 0, st>>>(slots, lat, ls, h);
}
void expert_down(const uint8_t* const* slots, const float* h, float* y, int P, cudaStream_t st) {
    k_expert_down<<<dim3(P, LAT / DN_ROWS), 256, 0, st>>>(slots, h, y);
}
void moe_sum(const float* y, const int* cpu, const float* ycpu, const float* wts, float* acc, int T, cudaStream_t st) {
    k_moe_sum<<<T, 256, 0, st>>>(y, cpu, ycpu, wts, acc);
}
void to_fp8(const uint16_t* w, const float* qs, uint8_t* out, int8_t* se, int64_t rows, int cols, cudaStream_t st) {
    k_to_fp8<<<blocks(rows * cols, 256), 256, 0, st>>>(w, qs, out, se, rows * cols, cols);
}
void bf16_to_f32(const uint16_t* x, float* y, int64_t n, cudaStream_t st) {
    k_bf16_to_f32<<<blocks(n, 256), 256, 0, st>>>(x, y, n);
}
__global__ void k_to_q4(const uint16_t* w, uint8_t* q, float* sc, int64_t blocks) {
    int64_t b = int64_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    float v = bf(w[b * 32 + lane]);
    float s = warp_max(fabsf(v)) / 7.f;
    uint32_t c = uint32_t((s > 0.f ? __float2int_rn(v / s) : 0) + 8);
    uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
    if ((lane & 1) == 0) q[b * 16 + lane / 2] = uint8_t(c | hi << 4);
    if (lane == 0) sc[b] = s;
}

void to_q4(const uint16_t* w, uint8_t* q, float* sc, int64_t rows, int cols, cudaStream_t st) {
    const int64_t nb = rows * cols / 32;
    k_to_q4<<<blocks(nb, 8), 256, 0, st>>>(w, q, sc, nb);
}

void to_q8(const uint16_t* w, int8_t* q, float* sc, int64_t rows, int cols, cudaStream_t st) {
    int64_t nb = rows * cols / 32;
    k_to_q8<<<blocks(nb, 8), 256, 0, st>>>(w, q, sc, nb);
}
void argmax(const float* x, int n, int* out, cudaStream_t st) {
    k_top_parts<<<TOP_PARTS, 1024, 0, st>>>(x, n);
    k_top_join<<<1, 32, 0, st>>>(out, nullptr);
}
void top_prob(const float* x, int n, int* out, float* p, cudaStream_t st) {
    k_top_parts<<<TOP_PARTS, 1024, 0, st>>>(x, n);
    k_top_join<<<1, 32, 0, st>>>(out, p);
}

}  // namespace m5
