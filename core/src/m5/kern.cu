#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cfloat>
#include <cub/block/block_scan.cuh>
#include <stdexcept>

#include "c12.cuh"
#include "geo.hpp"
#include "kdev.cuh"
#include "kern.cuh"

namespace m5 {

using namespace geo;

namespace {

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

// weights are read once a matvec: kept out of L1, which then holds the inputs every row of the warp's block reads
// (measured faster for FP8 at every width, for int8 past two tokens)
__device__ __forceinline__ uint4 ld_stream4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_stream2(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

// a 16-weight piece of each row: decoded to fp32 (FP8 times its power-of-two scale, or int8 times its fp32 scale)
__device__ __forceinline__ void fp8_piece(const uint8_t* __restrict__ W, const int8_t* __restrict__ S, int cols,
                                          int row, int i, float (&f)[16]) {
    uint4 q = ld_stream4(reinterpret_cast<const uint4*>(W + size_t(row) * cols) + i);
    float sc = pow2(S[size_t(row) * (cols / 32) + (i >> 1)]);
    const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 lo = fp8x2(uint16_t(u[j] & 0xffff)), hi = fp8x2(uint16_t(u[j] >> 16));
        f[4 * j] = lo.x * sc, f[4 * j + 1] = lo.y * sc, f[4 * j + 2] = hi.x * sc, f[4 * j + 3] = hi.y * sc;
    }
}

template <bool STREAM>
__device__ __forceinline__ void q8_piece(const int8_t* __restrict__ W, const float* __restrict__ S, int cols, int row,
                                         int i, float (&f)[16]) {
    const uint4* p = reinterpret_cast<const uint4*>(W + size_t(row) * cols) + i;
    uint4 q = STREAM ? ld_stream4(p) : __ldg(p);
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
    uint2 q = ld_stream2(reinterpret_cast<const uint2*>(W + size_t(row) * (cols / 2)) + i);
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
    mv16<T, RW>([&](int row, int i, float (&f)[16]) { q8_piece<(T > 2)>(W, S, cols, row, i, f); }, rows, cols, x, xs, y,
                ys);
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
__global__ void __launch_bounds__(128)
    k_gdp_prep(float* conv, const float* proj, const float* a_log, const float* dt_bias, float* sc) {
    const int t = blockIdx.x, h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float4 x[4][GK / 4];
    float* c = conv + size_t(t) * GCONV;
    float4* src = reinterpret_cast<float4*>(w == 0 ? c + h * GK : c + GQ + (h * NHH + w - 1) * GK) + lane;
    float4 a = *src;
    const float inv =
        rsqrtf(warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w) + IEPS) * (w == 0 ? rsqrtf(float(GK)) : 1.f);
    a.x *= inv, a.y *= inv, a.z *= inv, a.w *= inv;
    *src = a;
    x[w][lane] = a;
    __syncthreads();
    float* out = sc + (size_t(t) * GH + h) * GSC;
    for (int d = w; d < 6; d += 4) {
        const int i = d < 3 ? (d == 0 ? 2 : 3) : 0, j = d < 3 ? (d == 2 ? 2 : 1) : d - 2;
        const float4 u = x[i][lane], v = x[j][lane];
        const float dot = warp_sum(u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w);
        if (lane == 0) out[4 + d] = dot;
    }
    if (w == 0 && lane <= NHH) {
        const float* p = proj + size_t(t) * GPROJ + GCONV + GO;
        if (lane == 0) {
            const float dd = p[GH * NHH + h] + dt_bias[h];
            const float sp = dd > 20.f ? dd : log1pf(__expf(dd));
            out[0] = __expf(-__expf(a_log[h]) * sp);
        } else {
            out[lane] = sigm(p[h * NHH + lane - 1]);
        }
    }
}

__device__ __forceinline__ float f4(const float4& a, int e) {
    return e == 0 ? a.x : e == 1 ? a.y : e == 2 ? a.z : a.w;
}

constexpr int GDP_RING = 8, GDP_SLOT = (1 + NHH) * GK + 4 * NHH + GSC;

__device__ __forceinline__ void cp16(float* dst, const float* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
}

// The three updates and the output read the state as k_u.s and q.s; given k_u.k_v and q.k_u from the prep, all four
// follow from the decayed state before any update, so a token needs one reduction instead of four.
__global__ void __launch_bounds__(32)
    k_gdp_scan(const float* conv, const float* sc, float* S, float* o, int T, float* snap) {
    const int h = blockIdx.x, lane = threadIdx.x, rg = lane >> 2, cl = lane & 3, col0 = blockIdx.y * 4, col = col0 + cl;
    __shared__ __align__(16) float ring[GDP_RING][GDP_SLOT];
    auto issue = [&](int t) {
        if (t < T) {
            const float* c = conv + size_t(t) * GCONV;
            float* d = ring[t % GDP_RING];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int x = i * 32 + lane, v = x >> 5, off = (x & 31) * 4;
                cp16(d + v * GK + off, (v == 0 ? c + h * GK : c + GQ + (h * NHH + v - 1) * GK) + off);
            }
            if (lane < NHH)
                cp16(d + (1 + NHH) * GK + 4 * lane, c + GQ + GKD + (h * NHH + lane) * GV + col0);
            else if (lane < NHH + GSC / 4)
                cp16(d + (1 + NHH) * GK + 4 * NHH + 4 * (lane - NHH),
                     sc + (size_t(t) * GH + h) * GSC + 4 * (lane - NHH));
        }
        asm volatile("cp.async.commit_group;");
    };
    float* Sh = S + size_t(h) * GK * GV;
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) s[i * 4 + e] = Sh[(4 * rg + 32 * i + e) * GV + col];
#pragma unroll
    for (int d = 0; d < GDP_RING - 1; ++d) issue(d);
    for (int t = 0; t < T; ++t) {
        issue(t + GDP_RING - 1);
        asm volatile("cp.async.wait_group %0;" ::"n"(GDP_RING - 1));
        __syncwarp();
        const float* d = ring[t % GDP_RING];
        float4 x[4][4];
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[v][i] = *reinterpret_cast<const float4*>(d + v * GK + 4 * rg + 32 * i);
        float p[8] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sv = s[i * 4 + e];
                const int a = (i & 1) * 4;
#pragma unroll
                for (int u = 0; u < 4; ++u) p[a + u] = fmaf(sv, f4(x[(u + 1) & 3][i], e), p[a + u]);
            }
#pragma unroll
        for (int u = 0; u < 4; ++u) p[u] += p[4 + u];
#pragma unroll
        for (int m = 4; m < 32; m <<= 1)
#pragma unroll
            for (int u = 0; u < 4; ++u) p[u] += __shfl_xor_sync(0xffffffffu, p[u], m);
        const float* v = d + (1 + NHH) * GK;
        const float* c = v + 4 * NHH;
        const float g = c[0];
        const float d0 = c[1] * (v[cl] - g * p[0]);
        const float d1 = c[2] * (v[4 + cl] - g * p[1] - c[4] * d0);
        const float d2 = c[3] * (v[8 + cl] - g * p[2] - c[5] * d0 - c[6] * d1);
        if (rg == 0) o[size_t(t) * GO + h * GV + col] = g * p[3] + c[7] * d0 + c[8] * d1 + c[9] * d2;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float& sv = s[i * 4 + e];
                sv = fmaf(f4(x[3][i], e), d2, fmaf(f4(x[2][i], e), d1, fmaf(f4(x[1][i], e), d0, g * sv)));
            }
        if (snap && t + 1 < T) {
            float* sn = snap + (size_t(t) * GH + h) * GK * GV;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) sn[(4 * rg + 32 * i + e) * GV + col] = s[i * 4 + e];
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;");
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) Sh[(4 * rg + 32 * i + e) * GV + col] = s[i * 4 + e];
}

__global__ void k_gdp_gate_norm(const float* o, const float* proj, const float* w, float* y) {
    int t = blockIdx.x, g = blockIdx.y, i = threadIdx.x, idx = g * GV + i;
    float z = proj[size_t(t) * GPROJ + GCONV + idx];
    float x = o[size_t(t) * GO + idx] * z * sigm(z);
    float inv = rsqrtf(block_sum(x * x) / GV + EPS);
    y[size_t(t) * GO + idx] = x * inv * w[idx];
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
constexpr int UP_ROWS = 32;

// w1 rows: 8 lanes a row (3 of its 24 pieces each), 4 rows a warp, UP_ROWS rows a block
__device__ __forceinline__ void expert_up_rows(const uint8_t* e, const float* lat, int ls, float* h, int p) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane >> 3, q = lane & 7;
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

__global__ void __launch_bounds__(256) k_expert_up(const uint8_t* const* slots, const float* lat, int ls, float* h) {
    const uint8_t* e = slots[blockIdx.x];
    if (e) expert_up_rows(e, lat, ls, h, blockIdx.x);  // null: computed elsewhere (on the CPU)
}

// y zeroed here: the down pass's blocks add into it
__global__ void __launch_bounds__(256) k_expert_up_ram(const uint8_t* const* slots, const int* nmiss, const float* lat,
                                                       int ls, float* h, float* y, int* cpu) {
    if (*nmiss == 0) return;
    const int p = blockIdx.x;
    const uint8_t* e = slots[p];
    if (!e) return;
    if (blockIdx.y == 0) {
        for (int i = threadIdx.x; i < LAT; i += 256) y[size_t(p) * LAT + i] = 0.f;
        if (threadIdx.x == 0) cpu[p] = -1;
    }
    expert_up_rows(e, lat, ls, h, p);
}

// w2 by 32-column groups (geo::GROUPB), only the columns whose hidden value is nonzero: a block a pair and DN_TILE
// rows; a warp every 8th group, a lane 4 rows (2 code bytes a column), up to 4 columns' loads in flight, each group's
// column sums times its row scales
constexpr int DN_TILE = 128;
// RAM: weights read over the bus, where a column's loads wait a round trip: the groups split over RAM_SPLIT blocks (a
// warp each), their sums added into y
constexpr int RAM_SPLIT = 16;
template <bool RAM>
__global__ void __launch_bounds__(256)
    k_expert_down(const uint8_t* const* slots, const int* nmiss, const float* h, float* y) {
    const int p = blockIdx.x, r0 = blockIdx.y * DN_TILE, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (RAM && *nmiss == 0) return;
    if (!slots[p]) return;
    const uint8_t* e = slots[p] + DOWN;
    const int g0 = RAM ? blockIdx.z * 8 + warp : warp, gstep = RAM ? 8 * RAM_SPLIT : 8;
    __shared__ float x[FE], red[8][DN_TILE], lut[16];
    __shared__ uint32_t mask[DG];
    if (tid < 16) lut[tid] = kFp4[tid];
    for (int g = g0; g < DG; g += gstep) {
        const float v = h[size_t(p) * FE + g * 32 + lane];
        x[g * 32 + lane] = v;
        const uint32_t m = __ballot_sync(0xffffffffu, v != 0.f);
        if (lane == 0) mask[g] = m;
    }
    __syncthreads();
    float acc[4] = {};
    for (int g = g0; g < DG; g += gstep) {
        uint32_t m = mask[g];
        if (!m) continue;
        const uint8_t* G = e + size_t(g) * GROUPB;
        const uint8_t* C = G + LAT + r0 / 2 + 2 * lane;
        float z[4] = {};
        while (m) {
            int js[4], n = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if (m) js[u] = __ffs(m) - 1, m &= m - 1, n = u + 1;
            uint32_t b[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if (u < n) b[u] = __ldg(reinterpret_cast<const uint16_t*>(C + js[u] * (LAT / 2)));
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if (u < n) {
                    const float xv = x[g * 32 + js[u]];
#pragma unroll
                    for (int i = 0; i < 4; ++i) z[i] = fmaf(lut[(b[u] >> (4 * i)) & 15u], xv, z[i]);
                }
        }
        const uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(G + r0 + 4 * lane));
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(z[i], e8m0(uint8_t(sc >> (8 * i))), acc[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][4 * lane + i] = acc[i];
    __syncthreads();
    if (tid < DN_TILE) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += red[w][tid];
        if (RAM)
            atomicAdd(y + size_t(p) * LAT + r0 + tid, v);
        else
            y[size_t(p) * LAT + r0 + tid] = v;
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
void gdp_step(float* conv, const float* proj, const float* a_log, const float* dt_bias, float* S, float* o, float* sc,
              int T, cudaStream_t st, float* snap) {
    k_gdp_prep<<<dim3(T, GH), 128, 0, st>>>(conv, proj, a_log, dt_bias, sc);
    k_gdp_scan<<<dim3(GH, GV / 4), 32, 0, st>>>(conv, sc, S, o, T, snap);
}
void gdp_gate_norm(const float* o, const float* proj, const float* w, float* y, int T, cudaStream_t st) {
    k_gdp_gate_norm<<<dim3(T, GH), GV, 0, st>>>(o, proj, w, y);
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
    k_expert_down<false><<<dim3(P, LAT / DN_TILE), 256, 0, st>>>(slots, nullptr, h, y);
}
void experts_ram(const uint8_t* const* slots, const int* nmiss, const float* lat, int ls, float* h, float* y, int* cpu,
                 int P, cudaStream_t st) {
    k_expert_up_ram<<<dim3(P, FE / UP_ROWS), 256, 0, st>>>(slots, nmiss, lat, ls, h, y, cpu);
    k_expert_down<true><<<dim3(P, LAT / DN_TILE, RAM_SPLIT), 256, 0, st>>>(slots, nmiss, h, y);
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
