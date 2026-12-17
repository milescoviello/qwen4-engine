// The int8 chunk matmul kernel (mmq.cuh), a template over the int8 weight formats: the window kernels' quantized
// activations of many windows, each 32-block's two products (and, for formats with minimums, the min times the
// activation sum) scaled into fp32 as the window kernels do. A block of 8 warps takes 8 * NT weight tiles and G
// windows; the windows' fragments, scales (and sums) of each half super-block pass through shared memory once
// (cp.async, two stages).
#pragma once
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mma.cuh"
#include "mmv.cuh"

namespace q4::mmqk {

constexpr int kWarps = 8, kHalf = 4;  // warps a block; 32-blocks a stage

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}

// a stage: per window, [plane][32-block of the half][lane] fragments (uint4), then [32-block][token n] scales (float4),
// then for formats with minimums [32-block][token] activation sums (16 floats a 32-block, mmq_sums)
template <int G>
constexpr int kFrag = G * 2 * kHalf * 32;  // uint4
template <int G>
constexpr int kScale = G * kHalf * 8;  // float4
template <int G>
constexpr int kSums = G * kHalf * 4;  // uint4 of 4 floats
template <class F, int G>
constexpr int kStageBytes = (kFrag<G> + kScale<G> + (F::kMin ? kSums<G> : 0)) * 16;

// F: an int8 weight format (int8mm.cuh: Slab<NT>, load, codes, scales) with kMin, and for kMin mins(slab, j, ib);
// RES: the activations' residual term too (the window kernels' arithmetic), else the int8 term alone
template <class F, int NT, int G, bool RES>
__global__ void __launch_bounds__(256)
    k_mmq(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint4* __restrict__ frag,
          const float4* __restrict__ scale, const float* __restrict__ sums, int nwin, float* __restrict__ y) {
    extern __shared__ uint4 sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, c = lane & 3;
    const int nsb = K / 256, nkb = K / 32, nh = 2 * nsb;
    const int64_t tile0 = ((int64_t)blockIdx.x * kWarps + warp) * NT;
    const int w0 = blockIdx.y * G, nw = min(G, nwin - w0);
    const bool mine = tile0 * 8 < n_out;
    constexpr int kStage = kStageBytes<F, G> / 16;
    auto fr = [&](int h) { return sm + (h & 1) * kStage; };
    auto sc_of = [&](int h) { return reinterpret_cast<float4*>(fr(h) + kFrag<G>); };
    auto sx_of = [&](int h) { return reinterpret_cast<float*>(fr(h) + kFrag<G> + kScale<G>); };
    // stage h (32-blocks 4 h .. 4 h + 3) of every window: fragments, then scales
    auto stage = [&](int h) {
        uint4* d = fr(h);
        const int kb0 = h * kHalf;
        for (int x = threadIdx.x; x < G * 2 * kHalf * 32; x += 256) {
            const int l = x % 32, i = (x / 32) % kHalf, pl = (x / (32 * kHalf)) & 1, g = x / (64 * kHalf);
            if (g < nw) cp16(d + x, frag + ((int64_t)(w0 + g) * 2 * nkb + (int64_t)pl * nkb + kb0 + i) * 32 + l);
        }
        float4* s = reinterpret_cast<float4*>(d + kFrag<G>);
        for (int x = threadIdx.x; x < G * kHalf * 8; x += 256) {
            const int t = x % 8, i = (x / 8) % kHalf, g = x / (8 * kHalf);
            if (g < nw) cp16(s + x, scale + ((int64_t)(w0 + g) * nkb + kb0 + i) * 8 + t);
        }
        if constexpr (F::kMin) {
            float* m = reinterpret_cast<float*>(s + kScale<G>);
            for (int x = threadIdx.x; x < G * kHalf * 4; x += 256) {  // 16-byte copies: 4 tokens' sums
                const int q = x % 4, i = (x / 4) % kHalf, g = x / (4 * kHalf);
                if (g < nw) cp16(m + 4 * x, sums + (((int64_t)(w0 + g) * nkb + kb0 + i) * 16 + 4 * q));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[G][NT][4];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[g][j][0] = acc[g][j][1] = acc[g][j][2] = acc[g][j][3] = 0.0f;
    typename F::template Slab<NT> cur, nxt;
    if (mine) F::load(cur, W, tile0, nsb, 0, lane);
    stage(0);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb && mine) F::load(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int h = 2 * sb + half;
            if (h + 1 < nh) {
                stage(h + 1);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            const uint4* d = fr(h);
            const float4* s = sc_of(h);
            const float* m = sx_of(h);
            if (mine)
#pragma unroll
                for (int i = 0; i < kHalf; ++i) {
                    const int ib = half * kHalf + i;
                    int2 bv[NT];
                    float2 sw[NT], mw[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        bv[j] = F::codes(cur, j, ib);
                        sw[j] = F::scales(cur, j, ib);
                        if constexpr (F::kMin) mw[j] = F::mins(cur, j, ib);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (g >= nw) break;
                        const uint4 f0 = d[((g * 2) * kHalf + i) * 32 + lane];
                        const uint4 f1 = d[((g * 2 + 1) * kHalf + i) * 32 + lane];
                        const float4 sc = s[(g * kHalf + i) * 8 + n];
                        const int a[4] = {(int)f0.x, (int)f1.x, (int)f0.y, (int)f1.y};
                        const int ar[4] = {(int)f0.z, (int)f1.z, (int)f0.w, (int)f1.w};
                        const float dx[4] = {sc.x, sc.x, sc.z, sc.z}, dr[4] = {sc.y, sc.y, sc.w, sc.w};
                        float sx[4] = {};
                        if constexpr (F::kMin) {
                            const float* ms = m + (g * kHalf + i) * 16;
                            sx[0] = sx[1] = ms[n];
                            sx[2] = sx[3] = ms[n + 8];
                        }
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            int ci[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                            int cr[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                            mma_s8(ci, a, bv[j].x, bv[j].y);
                            if constexpr (RES) mma_s8(cr, ar, bv[j].x, bv[j].y);
                            const float s4[4] = {sw[j].x, sw[j].y, sw[j].x, sw[j].y};
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float vi = __int_as_float(ci[u]) - kMagic,
                                            vr = RES ? __int_as_float(cr[u]) - kMagic : 0.0f;
                                const float t = RES ? fmaf(vi, dx[u], vr * dr[u]) : vi * dx[u];
                                if constexpr (F::kMin)
                                    acc[g][j][u] =
                                        fmaf(s4[u], t, fmaf(-((u & 1) ? mw[j].y : mw[j].x), sx[u], acc[g][j][u]));
                                else
                                    acc[g][j][u] = fmaf(s4[u], t, acc[g][j][u]);
                            }
                        }
                    }
                }
            __syncthreads();
        }
        if (sb + 1 < nsb) cur = nxt;
    }
    if (!mine) return;
    for (int g = 0; g < nw; ++g)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int64_t t = (int64_t)(w0 + g) * 16 + (u < 2 ? n : n + 8);
                const int64_t row = (tile0 + j) * 8 + 2 * c + (u & 1);
                if (row < n_out) y[t * n_out + row] = acc[g][j][u];
            }
}

template <class F, int G, bool RES = true>
void launch_mmq(const uint8_t* W, int64_t rows, int K, const QAct& a, const float* sums, int nwin, float* y,
                cudaStream_t st, const char* what) {
    constexpr int NT = 2;
    if (rows % 16 != 0 || K % 256 != 0 || nwin < 1 || a.K != K)
        throw std::runtime_error(std::string(what) + ": bad shape");
    if (F::kMin != (sums != nullptr)) throw std::runtime_error(std::string(what) + ": activation sums mismatch");
    static const bool sized = cudaFuncSetAttribute(k_mmq<F, NT, G, RES>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   2 * kStageBytes<F, G>) == cudaSuccess;
    if (!sized) throw std::runtime_error(std::string(what) + ": cannot set the shared memory size");
    const int64_t tiles = rows / 8, per = (int64_t)kWarps * NT;
    const dim3 grid((unsigned)((tiles + per - 1) / per), (unsigned)((nwin + G - 1) / G));
    k_mmq<F, NT, G, RES><<<grid, 256, 2 * kStageBytes<F, G>, st>>>(W, rows, K, a.frag, a.scale, sums, nwin, y);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace q4::mmqk
