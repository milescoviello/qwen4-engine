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
    if constexpr (F == WFmt::MXFP4) {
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
        {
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
    GemmW w{WFmt::MXFP4, LAT, FE, nullptr, nullptr, nullptr, planes};
    launch<WFmt::MXFP4, Epi::F32Rows>(w, H, FE, hplane, 0, nullptr, pair_of, tiles, ntiles, W1B + S1B, Y, LAT, 0, st);
}

void split_bf16(const float* x, int xs, uint16_t* y, int cols, int T, cudaStream_t st) {
    int total = T * cols;
    k_split<<<(total + 255) / 256, 256, 0, st>>>(x, xs, y, cols, total);
}

}  // namespace m5
