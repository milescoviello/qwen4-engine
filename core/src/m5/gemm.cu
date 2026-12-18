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

#include "c12.cuh"
#include "gemm.cuh"
#include "geo.hpp"

namespace m5 {

using namespace geo;

namespace {

constexpr int BM = 128, BN = 64, BK = 32, LDS = BK + 8;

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

__device__ __forceinline__ float e8m0(uint8_t e) {
    return __uint_as_float(e ? uint32_t(e) << 23 : 0x00400000u);
}

// 16 weights of row r from column k (k a multiple of 16) as BF16 pairs
template <WFmt F>
__device__ __forceinline__ void load_w16(const GemmW& w, int r, int k, uint32_t (&o)[8]) {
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
                __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(uint8_t(u[j] >> (8 * b)), __NV_E2M1);
                float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
                o[4 * j + b] = pack(f.x * sc, f.y * sc);
            }
    }
}

// block tile: BM weight rows x BN tokens; 8 warps, 4 along the rows (32 each) by 2 along the tokens (32 each)
// x_of: the X row of each token (none: the token's own); y_of: the Y row of each token (none: its own)
template <WFmt F, Epi EP>
__global__ void __launch_bounds__(256)
    k_gemm(GemmW w, const uint16_t* __restrict__ X, int xs, int T, const int* __restrict__ x_of,
           const int* __restrict__ y_of, const GemmTile* __restrict__ tiles, uint64_t woff, uint64_t xplane,
           void* __restrict__ Y, int ys, uint64_t yplane) {
    // two stages: while a k-tile's MMAs run, the next tile's weights (decoded in registers) and tokens come in, so a
    // tile costs one barrier; every output's MMAs still run one after another along k (the same sums, bit for bit)
    __shared__ alignas(16) uint16_t sW[2][BM * LDS];
    __shared__ alignas(16) uint16_t sX[2][2][BN * LDS];
    __shared__ float sS[2][BM];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp & 3, wt = warp >> 2;
    int row0 = blockIdx.x * BM, tok0 = blockIdx.y * BN, ntok = T;
    if (tiles) {
        GemmTile g = tiles[blockIdx.y];
        w.w = static_cast<const uint8_t*>(g.w) + woff, tok0 = g.tok0, ntok = g.end;
    }
    float acc[2][4][4] = {};
    // the X row each thread loads (a token of this tile), -1 past the tile
    int xr = tid >> 2, xt = tok0 + xr, xrow = xt < ntok ? (x_of ? x_of[xt] : xt) : -1;
    const int wrow = tid >> 1, wk = (tid & 1) * 16, xk = (tid & 3) * 8;
    uint32_t o[8];
    uint4 v[2];
    float sv = 0.f;
    auto load = [&](int k0) {
        if (row0 + wrow < w.rows) {
            load_w16<F>(w, row0 + wrow, k0 + wk, o);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = 0;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
            v[h] = xrow >= 0 ? __ldg(reinterpret_cast<const uint4*>(X + h * xplane + size_t(xrow) * xs + k0 + xk))
                             : make_uint4(0, 0, 0, 0);
        if constexpr (F == WFmt::Q8)
            if (tid < BM) sv = row0 + tid < w.rows ? w.f[size_t(row0 + tid) * (w.cols / 32) + k0 / 32] : 0.f;
    };
    auto store = [&](int b) {
        uint4* d = reinterpret_cast<uint4*>(&sW[b][wrow * LDS + wk]);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]);
        d[1] = make_uint4(o[4], o[5], o[6], o[7]);
#pragma unroll
        for (int h = 0; h < 2; ++h) *reinterpret_cast<uint4*>(&sX[b][h][xr * LDS + xk]) = v[h];
        if constexpr (F == WFmt::Q8)
            if (tid < BM) sS[b][tid] = sv;
    };
    load(0);
    store(0);
    __syncthreads();
    for (int k0 = 0, b = 0; k0 < w.cols; k0 += BK, b ^= 1) {
        const bool more = k0 + BK < w.cols;
        if (more) load(k0 + BK);
        float tile[2][4][4] = {};
        float (&dst)[2][4][4] = F == WFmt::Q8 ? tile : acc;
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t a[2][4], bb[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                ldsm4(a[mi], &sW[b][(wr * 32 + mi * 16 + (lane & 15)) * LDS + ks + (lane >> 4) * 8]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    ldsm2(bb[ni], &sX[b][h][(wt * 32 + ni * 8 + (lane & 7)) * LDS + ks + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) mma_bf16(dst[mi][ni], a[mi], bb[ni]);
            }
        }
        if constexpr (F == WFmt::Q8) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[mi][ni][e] += tile[mi][ni][e] * sS[b][wr * 32 + mi * 16 + (lane >> 2) + (e >> 1) * 8];
        }
        if (more) store(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int r = row0 + wr * 32 + mi * 16 + (lane >> 2) + (e >> 1) * 8;
                int t = tok0 + wt * 32 + ni * 8 + (lane & 3) * 2 + (e & 1);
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

template <WFmt F, Epi EP>
void launch(const GemmW& w, const uint16_t* X, int xs, uint64_t xplane, int T, const int* x_of, const int* y_of,
            const GemmTile* tiles, int ntiles, uint64_t woff, void* Y, int ys, uint64_t yplane, cudaStream_t st) {
    dim3 grid((w.rows + BM - 1) / BM, tiles ? ntiles : (T + BN - 1) / BN);
    k_gemm<F, EP><<<grid, 256, 0, st>>>(w, X, xs, T, x_of, y_of, tiles, woff, xplane, Y, ys, yplane);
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
                     uint64_t hplane, cudaStream_t st) {
    GemmW w{WFmt::MXFP4, FE, LAT, nullptr, nullptr};
    launch<WFmt::MXFP4, Epi::SqReluBF16>(w, lat, LAT, uint64_t(T) * LAT, 0, token_of, nullptr, tiles, ntiles, 0, H, FE,
                                         hplane, st);
}

void gemm_experts_down(const uint16_t* H, uint64_t hplane, const int* pair_of, const GemmTile* tiles, int ntiles,
                       float* Y, cudaStream_t st) {
    GemmW w{WFmt::MXFP4, LAT, FE, nullptr, nullptr};
    launch<WFmt::MXFP4, Epi::F32Rows>(w, H, FE, hplane, 0, nullptr, pair_of, tiles, ntiles, W1B + S1B, Y, LAT, 0, st);
}

void split_bf16(const float* x, int xs, uint16_t* y, int cols, int T, cudaStream_t st) {
    int total = T * cols;
    k_split<<<(total + 255) / 256, 256, 0, st>>>(x, xs, y, cols, total);
}

}  // namespace m5
