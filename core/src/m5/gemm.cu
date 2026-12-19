// Tensor-core matmuls for prompt reading: Y[t][r] = sum_c W[r][c] X[t][c] over many tokens, the weights as the MMA's A
// operand (BF16, BF16 in 12.5 bits, FP8 with a power-of-two scale per 32, int8, or MXFP4 experts, all made BF16
// exactly in shared memory) and
// the tokens as B, each activation split into two BF16 (its rounding and the rest), both multiplied: the sums keep
// about 16 bits of each activation, as the fp32 matvecs of decoding do (one BF16 rounding moves this model's logits
// visibly). Grouped: each group is one expert's slot and the tokens routed to it.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <stdexcept>
#include <string>
#include <type_traits>

#include "c12.cuh"
#include "gemm.cuh"
#include "geo.hpp"

namespace m5 {

using namespace geo;

namespace {

constexpr int BM = 128, BK = 32, LDS = BK + 8;

__device__ __forceinline__ uint32_t smem(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
}

__device__ __forceinline__ void ldsm2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(smem(p)));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

__constant__ float kE2M1[16] = {0.f,  .5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e8m0(uint8_t e) {
    return __uint_as_float(e ? uint32_t(e) << 23 : 0x00400000u);
}

// a grouped down projection's (MXFP4G) 32-block at column k0, column j, rows gr .. gr + 15: their 8 code bytes (two
// rows a byte) and 16 scales (a byte a row); zeros past the rows
__device__ __forceinline__ void group_tile_load(const GemmW& w, int gr, int k0, int j, uint32_t (&q)[2],
                                                uint32_t (&sc)[4]) {
    q[0] = q[1] = sc[0] = sc[1] = sc[2] = sc[3] = 0;
    if (gr >= w.rows) return;
    const uint8_t* G = static_cast<const uint8_t*>(w.w) + size_t(k0 / 32) * 17 * size_t(w.rows);
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(G + w.rows + size_t(j) * (w.rows / 2) + gr / 2));
    const uint4 s = __ldg(reinterpret_cast<const uint4*>(G + gr));
    q[0] = c.x, q[1] = c.y, sc[0] = s.x, sc[1] = s.y, sc[2] = s.z, sc[3] = s.w;
}

// 16 weights of row r from column k (k a multiple of 16) as BF16 pairs
template <WFmt F>
__device__ __forceinline__ void load_w16(const GemmW& w, int r, int k, uint32_t (&o)[8],
                                         [[maybe_unused]] const float* lut) {
    if constexpr (F == WFmt::BF16) {
        const uint4* p = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w.w) + size_t(r) * w.cols + k);
        uint4 a = __ldg(p), b = __ldg(p + 1);
        o[0] = a.x, o[1] = a.y, o[2] = a.z, o[3] = a.w, o[4] = b.x, o[5] = b.y, o[6] = b.z, o[7] = b.w;
    } else if constexpr (F == WFmt::FP8) {
        uint4 q = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w.w) + size_t(r) * w.cols + k));
        float sc = __uint_as_float(uint32_t(w.s[size_t(r) * (w.cols / 32) + k / 32] + 127) << 23);
        const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(uint16_t(u[j] >> (16 * h)), __NV_E4M3);
                float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
                o[2 * j + h] = pack(f.x * sc, f.y * sc);
            }
    } else if constexpr (F == WFmt::C12) {
        const uint8_t* p = static_cast<const uint8_t*>(w.w);
        const uint64_t n = uint64_t(w.rows) * w.cols, at = uint64_t(r) * w.cols + k;
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(p + at));
        const uint2 nb = __ldg(reinterpret_cast<const uint2*>(p + n + at / 2));
        const uint4 tb = __ldg(reinterpret_cast<const uint4*>(p + n + n / 2 + at / 256 * 16));
        uint32_t u[4];
        c12_decode8(make_uint2(b.x, b.y), nb.x, tb, u);
        o[0] = u[0], o[1] = u[1], o[2] = u[2], o[3] = u[3];
        c12_decode8(make_uint2(b.z, b.w), nb.y, tb, u);
        o[4] = u[0], o[5] = u[1], o[6] = u[2], o[7] = u[3];
    } else if constexpr (F == WFmt::Q8) {
        // the int8 codes as they are (exact in BF16); the scale comes after the tile's sums
        uint4 q = __ldg(reinterpret_cast<const uint4*>(static_cast<const int8_t*>(w.w) + size_t(r) * w.cols + k));
        const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                o[2 * j + h] = pack(float(int8_t(u[j] >> (16 * h))), float(int8_t(u[j] >> (16 * h + 8))));
    } else {
        // an expert record: codes [rows][cols/2] then E8M0 scales [rows][cols/32]
        const uint8_t* base = static_cast<const uint8_t*>(w.w);
        uint2 q = __ldg(reinterpret_cast<const uint2*>(base + size_t(r) * (w.cols / 2) + k / 2));
        float sc = e8m0(base[size_t(w.rows) * (w.cols / 2) + size_t(r) * (w.cols / 32) + k / 32]);
        const uint32_t u[2] = {q.x, q.y};
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t c = (u[j] >> (8 * b)) & 255u;
                o[4 * j + b] = pack(lut[c & 15u] * sc, lut[c >> 4] * sc);
            }
    }
}

// block tile: BM weight rows x BN = 16 NT tokens; 8 warps, 4 along the rows (32 each) by 2 along the tokens (8 NT
// each): NT 4 for 64-token tiles (the grouped experts' tiles), 8 for 128 (each weight read half as often)
// x_of: the X row of each token (none: the token's own); y_of: the Y row of each token (none: its own)
template <WFmt F, Epi EP, int NT, int PL>
__global__ void __launch_bounds__(256)
    k_gemm(GemmW w, const uint16_t* __restrict__ X, int xs, int T, const int* __restrict__ x_of,
           const int* __restrict__ y_of, const GemmTile* __restrict__ tiles, uint64_t woff, uint64_t xplane,
           void* __restrict__ Y, int ys, uint64_t yplane) {
    __shared__ alignas(16) uint16_t sW[BM * LDS];
    constexpr int BN = 16 * NT, XR = BN / 64;  // tokens a tile, X rows a thread loads
    __shared__ alignas(16) uint16_t sX[2][BN * LDS];
    __shared__ float sS[BM], lut[16];  // E2M1 values by code (MXFP4: the conversion intrinsic is integer emulation)
    if constexpr (F == WFmt::MXFP4 || F == WFmt::MXFP4G) {
        if (threadIdx.x < 16) lut[threadIdx.x] = kE2M1[threadIdx.x];
        __syncthreads();
    }
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp & 3, wt = warp >> 2;
    int row0 = blockIdx.x * BM, tok0 = blockIdx.y * BN, ntok = T;
    if (tiles) {
        GemmTile g = tiles[blockIdx.y];
        w.w = static_cast<const uint8_t*>(g.w) + woff, tok0 = g.tok0, ntok = g.end;
    }
    float acc[2][NT][4] = {};
    // the X rows each thread loads (tokens of this tile), -1 past the tile
    int xrow[XR];
#pragma unroll
    for (int i = 0; i < XR; ++i) {
        const int xt = tok0 + (tid >> 2) + 64 * i;
        xrow[i] = xt < ntok ? (x_of ? x_of[xt] : xt) : -1;
    }
    for (int k0 = 0; k0 < w.cols; k0 += BK) {
        if constexpr (F == WFmt::MXFP4G) {
            const int j = tid & 31, r = (tid >> 5) * 16;
            uint32_t q[2], sc[4];
            group_tile_load(w, row0 + r, k0, j, q, sc);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sW[(r + i) * LDS + j] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(lut[(q[i / 8] >> (8 * (i / 2 % 4) + 4 * (i & 1))) & 15u] *
                                                             e8m0(uint8_t(sc[i / 4] >> (8 * (i % 4))))));
        } else {
            int r = tid >> 1, kk = (tid & 1) * 16, gr = row0 + r;
            uint32_t o[8];
            if (gr < w.rows) {
                load_w16<F>(w, gr, k0 + kk, o, lut);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = 0;
            }
            uint4* d = reinterpret_cast<uint4*>(&sW[r * LDS + kk]);
            d[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d[1] = make_uint4(o[4], o[5], o[6], o[7]);
        }
#pragma unroll
        for (int h = 0; h < PL; ++h)
#pragma unroll
            for (int i = 0; i < XR; ++i) {
                const int kk = (tid & 3) * 8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (xrow[i] >= 0)
                    v = __ldg(reinterpret_cast<const uint4*>(X + h * xplane + size_t(xrow[i]) * xs + k0 + kk));
                *reinterpret_cast<uint4*>(&sX[h][((tid >> 2) + 64 * i) * LDS + kk]) = v;
            }
        if constexpr (F == WFmt::Q8)
            if (tid < BM) sS[tid] = row0 + tid < w.rows ? w.f[size_t(row0 + tid) * (w.cols / 32) + k0 / 32] : 0.f;
        __syncthreads();
        float tile[2][NT][4] = {};
        float (&dst)[2][NT][4] = F == WFmt::Q8 ? tile : acc;
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t a[2][4], b[NT][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                ldsm4(a[mi], &sW[(wr * 32 + mi * 16 + (lane & 15)) * LDS + ks + (lane >> 4) * 8]);
#pragma unroll
            for (int h = 0; h < PL; ++h) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni)
                    ldsm2(b[ni], &sX[h][(wt * 8 * NT + ni * 8 + (lane & 7)) * LDS + ks + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) mma_bf16(dst[mi][ni], a[mi], b[ni]);
            }
        }
        if constexpr (F == WFmt::Q8) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[mi][ni][e] += tile[mi][ni][e] * sS[wr * 32 + mi * 16 + (lane >> 2) + (e >> 1) * 8];
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int r = row0 + wr * 32 + mi * 16 + (lane >> 2) + (e >> 1) * 8;
                int t = tok0 + wt * 8 * NT + ni * 8 + (lane & 3) * 2 + (e & 1);
                if (r >= w.rows || t >= ntok) continue;
                float v = acc[mi][ni][e];
                if constexpr (EP == Epi::SqReluBF16) {
                    v = CLAMP * tanhf(v / CLAMP);
                    v = v > 0.f ? v * v : 0.f;
                    __nv_bfloat16 hi = __float2bfloat16_rn(v);
                    static_cast<__nv_bfloat16*>(Y)[size_t(t) * ys + r] = hi;
                    static_cast<__nv_bfloat16*>(Y)[yplane + size_t(t) * ys + r] =
                        __float2bfloat16_rn(v - __bfloat162float(hi));
                } else if constexpr (EP == Epi::F32Rows) {
                    static_cast<float*>(Y)[size_t(y_of[t]) * ys + r] = v;
                } else {
                    static_cast<float*>(Y)[size_t(t) * ys + r] = v;
                }
            }
}

__global__ void k_split(const float* x, int xs, uint16_t* y, int cols, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float f = x[size_t(i / cols) * xs + i % cols];
    __nv_bfloat16 hi = __float2bfloat16_rn(f), lo = __float2bfloat16_rn(f - __bfloat162float(hi));
    y[i] = *reinterpret_cast<uint16_t*>(&hi);
    y[size_t(total) + i] = *reinterpret_cast<uint16_t*>(&lo);
}

// 64-token tiles (128 measured no faster); one or two activation planes
template <WFmt F, Epi EP>
void launch(const GemmW& w, const uint16_t* X, int xs, uint64_t xplane, int T, const int* x_of, const int* y_of,
            const GemmTile* tiles, int ntiles, uint64_t woff, void* Y, int ys, uint64_t yplane, cudaStream_t st) {
    const int rb = (w.rows + BM - 1) / BM;
    auto go = [&](auto nt, auto pl) {
        constexpr int NT = decltype(nt)::value, BN = 16 * NT;
        k_gemm<F, EP, NT, decltype(pl)::value><<<dim3(rb, tiles ? ntiles : (T + BN - 1) / BN), 256, 0, st>>>(
            w, X, xs, T, x_of, y_of, tiles, woff, xplane, Y, ys, yplane);
    };
    using N4 = std::integral_constant<int, 4>;
    if (w.planes == 1)
        go(N4{}, std::integral_constant<int, 1>{});
    else
        go(N4{}, std::integral_constant<int, 2>{});
}

// ---- the int8 path: weights and activations int8 in shared memory, one m16n8k32 MMA a 32-column block ----

constexpr int LDB = BK + 16;  // shared row stride in bytes (16-byte aligned, conflict-free ldmatrix rows)

// twice each E2M1 value by code: integers, exact in int8
__constant__ int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

template <bool U8>
__device__ __forceinline__ void mma_i8(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    if constexpr (U8)
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    else
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

constexpr int kMagicBits8 = 0x4B400000;  // an int32 sum started here reads as 1.5 * 2^23 + sum (|sum| < 2^22)
constexpr float kMagic8 = 12582912.0f;

// block tile: BM weight rows x 64 tokens; 8 warps, 4 along the rows (32 each) by 2 along the tokens (32 each). X: int8
// (U8: uint8) rows of xs bytes with scales XS rows of xs / 32; x_of / y_of as k_gemm's. Two stages: a 32-block's
// weights and tokens fetched into registers while the one before computes, then decoded (MXFP4: twice the E2M1 values)
// into the other shared buffer
template <WFmt F, Epi EP, bool U8>
__global__ void __launch_bounds__(256)
    k_gemm8(GemmW w, const uint8_t* __restrict__ X, const float* __restrict__ XS, int xs, int T,
            const int* __restrict__ x_of, const int* __restrict__ y_of, const GemmTile* __restrict__ tiles,
            uint64_t woff, void* __restrict__ Y, int ys, float* __restrict__ YS) {
    constexpr int NT = 4, BN = 64;
    __shared__ alignas(16) uint8_t sW[2][BM * LDB];
    __shared__ alignas(16) uint8_t sX[2][BN * LDB];
    __shared__ float sWS[2][BM], sXS[2][BN];
    __shared__ int8_t lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = kE2M1x2[threadIdx.x];
    __syncthreads();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp & 3, wt = warp >> 2;
    int row0 = blockIdx.x * BM, tok0 = blockIdx.y * BN, ntok = T;
    if (tiles) {
        GemmTile g = tiles[blockIdx.y];
        w.w = static_cast<const uint8_t*>(g.w) + woff, tok0 = g.tok0, ntok = g.end;
    }
    float acc[2][NT][4] = {};
    // the X row this thread loads (thread pairs: a token's two 16-byte halves), -1 past the tile
    const int xt = tok0 + (tid >> 1), xrow = tid < 2 * BN && xt < ntok ? (x_of ? x_of[xt] : xt) : -1;
    // the weight piece this thread loads: grouped, 16 rows of column j; else half (kk) of row r's 32 columns
    const int j = tid & 31, gr16 = (tid >> 5) * 16, r = tid >> 1, kk = (tid & 1) * 16, gr = row0 + r;
    // a 32-block's global data in registers, fetched a block ahead of its decode into shared memory
    uint4 fw = make_uint4(0, 0, 0, 0), fx = make_uint4(0, 0, 0, 0);
    uint32_t fs[4] = {};
    float fxs = 0.f;
    auto fetch = [&](int k0) {
        if constexpr (F == WFmt::MXFP4G) {
            uint32_t q[2];
            group_tile_load(w, row0 + gr16, k0, j, q, fs);
            fw.x = q[0], fw.y = q[1];
        } else if (gr < w.rows) {
            if constexpr (F == WFmt::Q8) {
                fw = __ldg(
                    reinterpret_cast<const uint4*>(static_cast<const int8_t*>(w.w) + size_t(gr) * w.cols + k0 + kk));
                fs[0] = __float_as_uint(w.f[size_t(gr) * (w.cols / 32) + k0 / 32]);
            } else {
                const uint8_t* base = static_cast<const uint8_t*>(w.w);
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(base + size_t(gr) * (w.cols / 2) + (k0 + kk) / 2));
                fw.x = q.x, fw.y = q.y;
                fs[0] = base[size_t(w.rows) * (w.cols / 2) + size_t(gr) * (w.cols / 32) + k0 / 32];
            }
        }
        if (xrow >= 0) {
            fx = __ldg(reinterpret_cast<const uint4*>(X + size_t(xrow) * xs + k0 + (tid & 1) * 16));
            fxs = XS[size_t(xrow) * (xs / 32) + k0 / 32];
        }
    };
    auto put = [&](int b) {
        if constexpr (F == WFmt::MXFP4G) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sW[b][(gr16 + i) * LDB + j] =
                    uint8_t(lut[((i < 8 ? fw.x : fw.y) >> (8 * (i / 2 % 4) + 4 * (i & 1))) & 15u]);
            if (j == 0)
#pragma unroll
                for (int i = 0; i < 16; ++i) sWS[b][gr16 + i] = 0.5f * e8m0(uint8_t(fs[i / 4] >> (8 * (i % 4))));
        } else {
            uint4 o = make_uint4(0, 0, 0, 0);
            float sc = 0.f;
            if (gr < w.rows) {
                if constexpr (F == WFmt::Q8) {
                    o = fw, sc = __uint_as_float(fs[0]);
                } else {
                    uint32_t u[4];
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const uint32_t x = q ? fw.y : fw.x;
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t v = 0;
#pragma unroll
                            for (int bb = 0; bb < 2; ++bb) {
                                const uint32_t c = (x >> (16 * h + 8 * bb)) & 255u;
                                v |= (uint32_t(uint8_t(lut[c & 15u])) | (uint32_t(uint8_t(lut[c >> 4])) << 8))
                                     << (16 * bb);
                            }
                            u[2 * q + h] = v;
                        }
                    }
                    o = make_uint4(u[0], u[1], u[2], u[3]), sc = 0.5f * e8m0(uint8_t(fs[0]));
                }
            }
            *reinterpret_cast<uint4*>(&sW[b][r * LDB + kk]) = o;
            if ((tid & 1) == 0) sWS[b][r] = sc;
        }
        if (tid < 2 * BN) {
            *reinterpret_cast<uint4*>(&sX[b][(tid >> 1) * LDB + (tid & 1) * 16]) = fx;
            if ((tid & 1) == 0) sXS[b][tid >> 1] = fxs;
        }
    };
    const int nkb = w.cols / BK;
    fetch(0);
    put(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int b = kb & 1;
        if (kb + 1 < nkb) fetch((kb + 1) * BK);
        uint32_t a[2][4], bf[NT][2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) ldsm4(a[mi], &sW[b][(wr * 32 + mi * 16 + (lane & 15)) * LDB + (lane >> 4) * 16]);
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
            ldsm2(bf[ni], &sX[b][(wt * 32 + ni * 8 + (lane & 7)) * LDB + ((lane >> 3) & 1) * 16]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                int c[4] = {kMagicBits8, kMagicBits8, kMagicBits8, kMagicBits8};
                mma_i8<U8>(c, a[mi], bf[ni]);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float ws = sWS[b][wr * 32 + mi * 16 + (lane >> 2) + (e >> 1) * 8];
                    const float xsc = sXS[b][wt * 32 + ni * 8 + (lane & 3) * 2 + (e & 1)];
                    acc[mi][ni][e] = fmaf((__int_as_float(c[e]) - kMagic8) * ws, xsc, acc[mi][ni][e]);
                }
            }
        if (kb + 1 < nkb) put(b ^ 1);
        __syncthreads();
    }
    if constexpr (EP == Epi::SqReluU8) {
        // each token's 32 outputs of this warp's rows (one 32-block of H): squared relu, then uint8 with their scale
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
            for (int ec = 0; ec < 2; ++ec) {
                float v[4], mx = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float x = CLAMP * tanhf(acc[q >> 1][ni][(q & 1) * 2 + ec] / CLAMP);
                    v[q] = x > 0.f ? x * x : 0.f;
                    mx = fmaxf(mx, v[q]);
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const int t = tok0 + wt * 32 + ni * 8 + (lane & 3) * 2 + ec;
                if (t >= ntok || row0 >= w.rows) continue;
                const float sc = mx / 255.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = row0 + wr * 32 + (q >> 1) * 16 + (lane >> 2) + (q & 1) * 8;
                    static_cast<uint8_t*>(Y)[size_t(t) * ys + r] = mx > 0.f ? uint8_t(rintf(v[q] / sc)) : 0;
                }
                if ((lane >> 2) == 0) YS[size_t(t) * (ys / 32) + (row0 + wr * 32) / 32] = sc;
            }
    } else {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < NT; ++ni)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int r = row0 + wr * 32 + mi * 16 + (lane >> 2) + (e >> 1) * 8;
                    int t = tok0 + wt * 32 + ni * 8 + (lane & 3) * 2 + (e & 1);
                    if (r >= w.rows || t >= ntok) continue;
                    if constexpr (EP == Epi::F32Rows)
                        static_cast<float*>(Y)[size_t(y_of[t]) * ys + r] = acc[mi][ni][e];
                    else
                        static_cast<float*>(Y)[size_t(t) * ys + r] = acc[mi][ni][e];
                }
    }
}

// a warp per (row, 32-block)
__global__ void k_quant8(const float* __restrict__ x, int xs, int8_t* __restrict__ y, float* __restrict__ s, int cols,
                         int T) {
    const int nb = cols / 32, wi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (wi >= T * nb) return;
    const int t = wi / nb, b = wi % nb;
    const float v = x[size_t(t) * xs + b * 32 + lane];
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = mx / 127.f;
    y[size_t(t) * cols + b * 32 + lane] = mx > 0.f ? int8_t(rintf(v / sc)) : 0;
    if (lane == 0) s[size_t(t) * nb + b] = sc;
}

template <WFmt F, Epi EP, bool U8>
void launch8(const GemmW& w, const uint8_t* X, const float* XS, int xs, int T, const int* x_of, const int* y_of,
             const GemmTile* tiles, int ntiles, uint64_t woff, void* Y, int ys, float* YS, cudaStream_t st) {
    const int rb = (w.rows + BM - 1) / BM;
    k_gemm8<F, EP, U8>
        <<<dim3(rb, tiles ? ntiles : (T + 63) / 64), 256, 0, st>>>(w, X, XS, xs, T, x_of, y_of, tiles, woff, Y, ys, YS);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gemm8: ") + cudaGetErrorString(e));
}

}  // namespace

void gemm(const GemmW& w, const uint16_t* X, int xs, int T, float* Y, int ys, cudaStream_t st) {
    if (w.cols % BK != 0 || xs % 8 != 0) throw std::runtime_error("gemm: columns must be a multiple of 32");
    if (w.fmt == WFmt::C12 && w.cols % 256 != 0) throw std::runtime_error("gemm: 12.5-bit columns, a multiple of 256");
    if (w.fmt == WFmt::BF16)
        launch<WFmt::BF16, Epi::F32>(w, X, xs, uint64_t(T) * xs, T, nullptr, nullptr, nullptr, 0, 0, Y, ys, 0, st);
    else if (w.fmt == WFmt::FP8)
        launch<WFmt::FP8, Epi::F32>(w, X, xs, uint64_t(T) * xs, T, nullptr, nullptr, nullptr, 0, 0, Y, ys, 0, st);
    else if (w.fmt == WFmt::Q8)
        launch<WFmt::Q8, Epi::F32>(w, X, xs, uint64_t(T) * xs, T, nullptr, nullptr, nullptr, 0, 0, Y, ys, 0, st);
    else if (w.fmt == WFmt::C12)
        launch<WFmt::C12, Epi::F32>(w, X, xs, uint64_t(T) * xs, T, nullptr, nullptr, nullptr, 0, 0, Y, ys, 0, st);
    else
        throw std::runtime_error("gemm: MXFP4 weights go through the grouped matmuls");
}

void gemm_experts_up(const uint16_t* lat, int T, const int* token_of, const GemmTile* tiles, int ntiles, uint16_t* H,
                     uint64_t hplane, cudaStream_t st, int planes) {
    GemmW w{WFmt::MXFP4, FE, LAT, nullptr, nullptr, nullptr, planes};
    launch<WFmt::MXFP4, Epi::SqReluBF16>(w, lat, LAT, uint64_t(T) * LAT, 0, token_of, nullptr, tiles, ntiles, 0, H, FE,
                                         hplane, st);
}

void gemm_experts_down(const uint16_t* H, uint64_t hplane, const int* pair_of, const GemmTile* tiles, int ntiles,
                       float* Y, cudaStream_t st, int planes) {
    GemmW w{WFmt::MXFP4G, LAT, FE, nullptr, nullptr, nullptr, planes};
    launch<WFmt::MXFP4G, Epi::F32Rows>(w, H, FE, hplane, 0, nullptr, pair_of, tiles, ntiles, DOWN, Y, LAT, 0, st);
}

void quant8(const float* x, int xs, int8_t* y, float* s, int cols, int T, cudaStream_t st) {
    if (cols % 32 != 0) throw std::runtime_error("quant8: columns a multiple of 32");
    const int n = T * (cols / 32);
    k_quant8<<<(n + 7) / 8, 256, 0, st>>>(x, xs, y, s, cols, T);
}

// ---- the pipelined int8 matmul (Q8 weights): 128 rows x 128 tokens a block, 3 stages of 32 columns in flight ----
constexpr int P_BN = 128, P_ST = 3, P_TILE = BM * LDB, P_STAGE = 2 * P_TILE + 2 * BM * 4;

__device__ __forceinline__ void cp16z(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4z(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem(dst)), "l"(src), "r"(ok ? 4 : 0));
}

// 8 warps, 2 along the rows (64 each) by 4 along the tokens (32 each); a stage's loads: a 16-byte piece of a weight row
// and of a token row a thread, then one scale a thread (threads 0..127 the rows', 128..255 the tokens'), zeros past the
// matrix; each 32-block's sums scaled as the one-stage kernel's (the same results). The token blocks run along x, so
// the blocks running together share a weight tile (read once) and the activations stay in L2.
__global__ void __launch_bounds__(256) k_gemm8p(GemmW w, const int8_t* __restrict__ X, const float* __restrict__ XS,
                                                int T, float* __restrict__ Y, int ys) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp & 1, wt = warp >> 1;
    const int tok0 = blockIdx.x * P_BN, row0 = blockIdx.y * BM, nkb = w.cols / BK;
    const int lr = tid >> 1, lk = (tid & 1) * 16, sr = tid & 127;
    const bool rok = row0 + lr < w.rows, tok = tok0 + lr < T, srow = tid < 128;
    const bool sok = srow ? row0 + sr < w.rows : tok0 + sr < T;
    const int8_t* wsrc = static_cast<const int8_t*>(w.w) + size_t(rok ? row0 + lr : 0) * w.cols + lk;
    const int8_t* xsrc = X + size_t(tok ? tok0 + lr : 0) * w.cols + lk;
    const float* ssrc = srow ? w.f + size_t(sok ? row0 + sr : 0) * nkb : XS + size_t(sok ? tok0 + sr : 0) * nkb;
    auto load = [&](int kb) {
        uint8_t* d = sm + (kb % P_ST) * P_STAGE;
        cp16z(d + lr * LDB + lk, wsrc + size_t(kb) * BK, rok);
        cp16z(d + P_TILE + lr * LDB + lk, xsrc + size_t(kb) * BK, tok);
        cp4z(d + 2 * P_TILE + (srow ? 0 : BM * 4) + sr * 4, ssrc + kb, sok);
    };
    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < P_ST - 1; ++s) {
        if (s < nkb) load(s);
        asm volatile("cp.async.commit_group;");
    }
    for (int kb = 0; kb < nkb; ++kb) {
        asm volatile("cp.async.wait_group %0;" ::"n"(P_ST - 2));
        __syncthreads();
        if (kb + P_ST - 1 < nkb) load(kb + P_ST - 1);
        asm volatile("cp.async.commit_group;");
        const uint8_t* sW = sm + (kb % P_ST) * P_STAGE;
        const uint8_t* sX = sW + P_TILE;
        const float* sWS = reinterpret_cast<const float*>(sW + 2 * P_TILE);
        const float* sXS = sWS + BM;
        uint32_t a[4][4], b[4][2];
        float ws[4][2], xs[4][2];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            ldsm4(a[mi], &sW[(wr * 64 + mi * 16 + (lane & 15)) * LDB + (lane >> 4) * 16]);
            ws[mi][0] = sWS[wr * 64 + mi * 16 + (lane >> 2)], ws[mi][1] = sWS[wr * 64 + mi * 16 + (lane >> 2) + 8];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ldsm2(b[ni], &sX[(wt * 32 + ni * 8 + (lane & 7)) * LDB + ((lane >> 3) & 1) * 16]);
            xs[ni][0] = sXS[wt * 32 + ni * 8 + (lane & 3) * 2], xs[ni][1] = sXS[wt * 32 + ni * 8 + (lane & 3) * 2 + 1];
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c[4] = {kMagicBits8, kMagicBits8, kMagicBits8, kMagicBits8};
                mma_i8<false>(c, a[mi], b[ni]);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[mi][ni][e] =
                        fmaf((__int_as_float(c[e]) - kMagic8) * ws[mi][e >> 1], xs[ni][e & 1], acc[mi][ni][e]);
            }
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row0 + wr * 64 + mi * 16 + (lane >> 2) + (e >> 1) * 8;
                const int t = tok0 + wt * 32 + ni * 8 + (lane & 3) * 2 + (e & 1);
                if (r < w.rows && t < T) Y[size_t(t) * ys + r] = acc[mi][ni][e];
            }
}

void gemm8_simple(const GemmW& w, const int8_t* X, const float* XS, int T, float* Y, int ys, cudaStream_t st) {
    if (w.fmt != WFmt::Q8 || w.cols % BK != 0)
        throw std::runtime_error("gemm8: int8 weights, columns a multiple of 32");
    launch8<WFmt::Q8, Epi::F32, false>(w, reinterpret_cast<const uint8_t*>(X), XS, w.cols, T, nullptr, nullptr, nullptr,
                                       0, 0, Y, ys, nullptr, st);
}

void gemm8(const GemmW& w, const int8_t* X, const float* XS, int T, float* Y, int ys, cudaStream_t st) {
    if (w.fmt != WFmt::Q8 || w.cols % BK != 0)
        throw std::runtime_error("gemm8: int8 weights, columns a multiple of 32");
    k_gemm8p<<<dim3((T + P_BN - 1) / P_BN, (w.rows + BM - 1) / BM), 256, P_ST * P_STAGE, st>>>(w, X, XS, T, Y, ys);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gemm8: ") + cudaGetErrorString(e));
}

void gemm8_experts_up(const int8_t* lat, const float* lats, const int* token_of, const GemmTile* tiles, int ntiles,
                      uint8_t* H, float* HS, cudaStream_t st) {
    GemmW w{WFmt::MXFP4, FE, LAT, nullptr, nullptr, nullptr, 1};
    launch8<WFmt::MXFP4, Epi::SqReluU8, false>(w, reinterpret_cast<const uint8_t*>(lat), lats, LAT, 0, token_of,
                                               nullptr, tiles, ntiles, 0, H, FE, HS, st);
}

void gemm8_experts_down(const uint8_t* H, const float* HS, const int* pair_of, const GemmTile* tiles, int ntiles,
                        float* Y, cudaStream_t st) {
    GemmW w{WFmt::MXFP4G, LAT, FE, nullptr, nullptr, nullptr, 1};
    launch8<WFmt::MXFP4G, Epi::F32Rows, true>(w, H, HS, FE, 0, nullptr, pair_of, tiles, ntiles, DOWN, Y, LAT, nullptr,
                                              st);
}

void split_bf16(const float* x, int xs, uint16_t* y, int cols, int T, cudaStream_t st) {
    int total = T * cols;
    k_split<<<(total + 255) / 256, 256, 0, st>>>(x, xs, y, cols, total);
}

}  // namespace m5
