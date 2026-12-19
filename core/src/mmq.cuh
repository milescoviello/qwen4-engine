// The matmul over a prompt chunk on the int8 tensor cores: each token's activations as int8 with one scale per 32
// values (8-bit activations), the weights' integer codes as stored, each 32-block's int32 sums scaled per row and token
// (and offset by the row's minimum times the token's activation sum, for formats with minimums) into fp32.
// A block of 8 warps takes 8 * NT weight tiles (8 rows each) and G 16-token windows; the windows' activations of each
// half super-block pass through shared memory once for all its warps (cp.async, two stages). The windows' groups run
// along x, so blocks running together read the same weight tiles (from L2 after the first).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "mma.cuh"

namespace q4 {

/// x [T][K] (with swiglu, [T][2K]: gate | up, silu(gate) * up taken) as the int8 prompt activations of ceil(T / 16)
/// windows (zeros past T): per window w and 32-block kb, frag[((w * K / 32 + kb) * 2 + plane) * 32 + lane] holds k
/// 4c .. 4c + 3 (.x) and 16 + 4c .. 16 + 4c + 3 (.y) of token 8 plane + lane / 4 (c = lane % 4), and
/// sc[(w * K / 32 + kb) * 16 + t] = {d, d * sum of the codes} of the window's token t (value = d * code).
void prep_q8(const float* x, int T, int K, bool swiglu, uint2* frag, float2* sc, cudaStream_t st);

namespace i8q {

__device__ __forceinline__ void mma16_s8(int (&c)[4], int a0, int a1, int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

// formats whose scales cover 16 values (F::kSplit): two k16 products a 32-block, scaled apart
template <class F, class = void>
struct Split : std::false_type {};
template <class F>
struct Split<F, std::void_t<decltype(F::kSplit)>> : std::bool_constant<F::kSplit> {};

constexpr int kWarps = 8, kHalf = 4;                                       // warps a block; 32-blocks a stage
constexpr int kFragBytes = kHalf * 2 * 32 * 8, kScBytes = kHalf * 16 * 8;  // a window's stage
template <int G>
constexpr int kSmem = 2 * G * (kFragBytes + kScBytes);

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}

// F: Slab<NT>, load, codes8 (the lane's two int8 words of 32-block ib: k 4c.. and 16 + 4c..), scale (rows 2c, 2c + 1),
// scale_hi (kSplit: of the second 16), min (kMin: subtracted times the activation sums)
template <class F, int NT, int G>
__global__ void __launch_bounds__(256)
    k_mmq(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint2* __restrict__ frag,
          const float2* __restrict__ sc, int nwin, float* __restrict__ y) {
    extern __shared__ __align__(16) uint8_t smq[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2;
    const int nsb = K / 256, nkb = K / 32, nh = 2 * nsb;
    const int64_t tile0 = ((int64_t)blockIdx.y * kWarps + warp) * NT;
    const int w0 = blockIdx.x * G, nw = min(G, nwin - w0);
    const bool mine = tile0 * 8 < n_out;
    // stage h: per window g, its frag of the half super-block's 4 32-blocks, then their scales
    auto stage = [&](int h) {
        uint8_t* d = smq + (h & 1) * G * (kFragBytes + kScBytes);
        const int kb0 = h * kHalf;
        for (int x = threadIdx.x; x < G * (kFragBytes + kScBytes) / 16; x += 256) {
            const int g = x / ((kFragBytes + kScBytes) / 16), o = x % ((kFragBytes + kScBytes) / 16);
            if (g >= nw) continue;
            const int64_t wk = (int64_t)(w0 + g) * nkb + kb0;
            if (o < kFragBytes / 16)
                cp16(d + g * kFragBytes + 16 * o, reinterpret_cast<const uint8_t*>(frag + wk * 64) + 16 * o);
            else
                cp16(d + G * kFragBytes + g * kScBytes + 16 * (o - kFragBytes / 16),
                     reinterpret_cast<const uint8_t*>(sc + wk * 16) + 16 * (o - kFragBytes / 16));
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
            const uint8_t* d = smq + half * G * (kFragBytes + kScBytes);
            const uint2* sf = reinterpret_cast<const uint2*>(d);
            const float2* ss = reinterpret_cast<const float2*>(d + G * kFragBytes);
            if (mine)
#pragma unroll
                for (int i = 0; i < kHalf; ++i) {
                    const int ib = half * kHalf + i;
                    int2 b[NT];
                    float2 sw[NT], sh[NT], mn[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        b[j] = F::codes8(cur, j, ib);
                        sw[j] = F::scale(cur, j, ib);
                        if constexpr (Split<F>::value) sh[j] = F::scale_hi(cur, j, ib);
                        if constexpr (F::kMin) mn[j] = F::min(cur, j, ib);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (g >= nw) break;
                        const uint2 p0 = sf[(g * kHalf + i) * 64 + lane], p1 = sf[(g * kHalf + i) * 64 + 32 + lane];
                        const float2 t0 = ss[(g * kHalf + i) * 16 + gid], t1 = ss[(g * kHalf + i) * 16 + gid + 8];
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            if constexpr (Split<F>::value) {
                                int c0[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                                int c1[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                                mma16_s8(c0, (int)p0.x, (int)p1.x, b[j].x);
                                mma16_s8(c1, (int)p0.y, (int)p1.y, b[j].y);
#pragma unroll
                                for (int u = 0; u < 4; ++u) {
                                    const float v0 = __int_as_float(c0[u]) - kMagic,
                                                v1 = __int_as_float(c1[u]) - kMagic;
                                    const float dx = u < 2 ? t0.x : t1.x;
                                    const float s0 = (u & 1) ? sw[j].y : sw[j].x, s1 = (u & 1) ? sh[j].y : sh[j].x;
                                    acc[g][j][u] = fmaf(dx, fmaf(v0, s0, v1 * s1), acc[g][j][u]);
                                }
                            } else {
                                int c[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                                const int a[4] = {(int)p0.x, (int)p1.x, (int)p0.y, (int)p1.y};
                                mma_s8(c, a, b[j].x, b[j].y);
#pragma unroll
                                for (int u = 0; u < 4; ++u) {
                                    const float v = __int_as_float(c[u]) - kMagic;
                                    const float2 t = u < 2 ? t0 : t1;
                                    acc[g][j][u] = fmaf(((u & 1) ? sw[j].y : sw[j].x) * t.x, v, acc[g][j][u]);
                                    if constexpr (F::kMin)
                                        acc[g][j][u] = fmaf(-((u & 1) ? mn[j].y : mn[j].x), t.y, acc[g][j][u]);
                                }
                            }
                        }
                    }
                }
            __syncthreads();
        }
        if (sb + 1 < nsb) cur = nxt;
    }
    if (!mine) return;
    const int c4 = lane & 3;
    for (int g = 0; g < nw; ++g)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int64_t t = (int64_t)(w0 + g) * 16 + (u < 2 ? gid : gid + 8);
                const int64_t row = (tile0 + j) * 8 + 2 * c4 + (u & 1);
                if (row < n_out) y[t * n_out + row] = acc[g][j][u];
            }
}

template <class F, int G>
void launch(const uint8_t* W, int64_t rows, int K, const uint2* frag, const float2* sc, int nwin, float* y,
            cudaStream_t st, const char* what) {
    constexpr int NT = 2;
    if (rows % 16 != 0 || K % 256 != 0 || nwin < 1) throw std::runtime_error(std::string(what) + ": bad shape");
    static bool sized = false;
    if (!sized) {
        cudaFuncSetAttribute(k_mmq<F, NT, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem<G>);
        sized = true;
    }
    const int64_t tiles = rows / 8, per = (int64_t)kWarps * NT;
    const dim3 grid((unsigned)((nwin + G - 1) / G), (unsigned)((tiles + per - 1) / per));
    k_mmq<F, NT, G><<<grid, 256, kSmem<G>, st>>>(W, rows, K, frag, sc, nwin, y);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace i8q
}  // namespace q4
