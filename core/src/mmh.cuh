// Within each 16-wide K step a lane holds 4 consecutive K of one token (activations) and of one weight row: the tiled
// weight formats give lane (n, c) of a 32-block the K 4c..4c+3 and 16+4c..16+4c+3 of row n, so the 32-block is two
// m16n8k16 steps whose K order (slot 2c, 2c+1, 2c+8, 2c+9 <- K 4c..4c+3) is the same for both operands.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "int8mm.cuh"

namespace q4::hgemm {

constexpr int kWarps = 8, kHalf = 4;

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t h2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void bytes_h2(uint32_t w, unsigned short k, uint32_t& lo, uint32_t& hi) {
    const uint32_t l = __byte_perm(w, 0x64646464u, 0x5140), h = __byte_perm(w, 0x64646464u, 0x5342);
    const __half2 kk = __halves2half2(__ushort_as_half(k), __ushort_as_half(k));
    const __half2 a = __hsub2(*reinterpret_cast<const __half2*>(&l), kk);
    const __half2 b = __hsub2(*reinterpret_cast<const __half2*>(&h), kk);
    lo = *reinterpret_cast<const uint32_t*>(&a);
    hi = *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ void s8_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    bytes_h2(w ^ 0x80808080u, 0x6480, lo, hi);
}
__device__ __forceinline__ void u8_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    bytes_h2(w, 0x6400, lo, hi);
}
constexpr uint32_t kOnesH2 = 0x3C003C00u;

struct HIq4 {
    static constexpr bool kMin = false;
    template <int NT>
    using Slab = i8::Iq4Fmt::Slab<NT>;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        i8::Iq4Fmt::load(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const int2 q = i8::Iq4Fmt::codes(s, j, ib);
        s8_h2((uint32_t)q.x, b[0], b[1]);
        s8_h2((uint32_t)q.y, b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return i8::Iq4Fmt::scales(s, j, ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>&, int, int) {
        return make_float2(0.0f, 0.0f);
    }
};
struct HIq4Nl {
    static constexpr bool kMin = false;
    template <int NT>
    using Slab = i8::Iq4NlFmt::Slab<NT>;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        i8::Iq4NlFmt::load(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const int2 q = i8::Iq4NlFmt::codes(s, j, ib);
        s8_h2((uint32_t)q.x, b[0], b[1]);
        s8_h2((uint32_t)q.y, b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return i8::Iq4NlFmt::scales(s, j, ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>&, int, int) {
        return make_float2(0.0f, 0.0f);
    }
};

template <class F, class = void>
struct Split16 : std::false_type {};
template <class F>
struct Split16<F, std::void_t<decltype(F::kSplit)>> : std::bool_constant<F::kSplit> {};

template <class F, int NT>
__device__ __forceinline__ void scales(const typename F::template Slab<NT>& s, int j, int ib, float2& lo, float2& hi) {
    lo = F::scale(s, j, ib);
    if constexpr (Split16<F>::value)
        hi = F::scale_hi(s, j, ib);
    else
        hi = lo;
}

template <class F, int NT>
__device__ __forceinline__ void block_sums(const uint32_t (&a)[2][4], const uint32_t (&b)[NT][4],
                                           const float2 (&sc)[NT], const float2 (&sh)[NT], const float2 (&mn)[NT],
                                           const float (&sx)[4], float (&acc)[NT][4]) {
    if constexpr (Split16<F>::value) {
        float p[2][NT][4] = {};
#pragma unroll
        for (int st = 0; st < 2; ++st)
#pragma unroll
            for (int j = 0; j < NT; ++j) mma_f16(p[st][j], a[st], b[j][2 * st], b[j][2 * st + 1]);
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc[j][u] = fmaf(p[0][j][u], (u & 1) ? sc[j].y : sc[j].x, acc[j][u]);
                acc[j][u] = fmaf(p[1][j][u], (u & 1) ? sh[j].y : sh[j].x, acc[j][u]);
            }
        return;
    }
    float p[NT][4] = {};
#pragma unroll
    for (int st = 0; st < 2; ++st)
#pragma unroll
        for (int j = 0; j < NT; ++j) mma_f16(p[j], a[st], b[j][2 * st], b[j][2 * st + 1]);
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float s = (u & 1) ? sc[j].y : sc[j].x;
            acc[j][u] = fmaf(p[j][u], s, acc[j][u]);
            if (F::kMin) acc[j][u] = fmaf(-((u & 1) ? mn[j].y : mn[j].x), sx[u], acc[j][u]);
        }
}

void act_sums_h(const uint2* frag, int nwin, int K, float* sums, cudaStream_t st);

template <class F, int NT, int MT, class A>
__device__ __forceinline__ void tile_sums_h(const uint8_t* __restrict__ W, int64_t tile0, int nsb, const A& act,
                                            int lane, float (&acc)[MT][NT][4]) {
    static_assert(!F::kMin, "tile_sums_h: formats without minimums");
    const float no_sums[4] = {};
    typename F::template Slab<NT> cur, nxt;
    F::load(cur, W, tile0, nsb, 0, lane);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) F::load(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t b[NT][4];
            float2 sc[NT], sh[NT], mn[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                F::codes(cur, j, ib, b[j]);
                scales<F, NT>(cur, j, ib, sc[j], sh[j]);
                mn[j] = F::min(cur, j, ib);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                uint32_t a[2][4];
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    uint2 p0, p1;
                    act.load(m, sb * 16 + ib * 2 + st, p0, p1);
                    a[st][0] = p0.x, a[st][1] = p1.x, a[st][2] = p0.y, a[st][3] = p1.y;
                }
                block_sums<F, NT>(a, b, sc, sh, mn, no_sums, acc[m]);
            }
        }
        if (sb + 1 < nsb) cur = nxt;
    }
}

template <int G>
constexpr int kStage = G * 2 * 2 * kHalf * 32;
template <int G>
constexpr int kSmem = 2 * kStage<G> * 8;

template <class F, int NT, int G, bool WINDOWS_FIRST>
__global__ void __launch_bounds__(256)
    k_mmh(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint2* __restrict__ frag, int nwin,
          const float* __restrict__ sums, float* __restrict__ y) {
    extern __shared__ uint2 sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nsb = K / 256, ns = K / 16, nh = 2 * nsb;
    const int64_t tile0 = ((int64_t)(WINDOWS_FIRST ? blockIdx.y : blockIdx.x) * kWarps + warp) * NT;
    const int w0 = (WINDOWS_FIRST ? blockIdx.x : blockIdx.y) * G, nw = min(G, nwin - w0);
    const bool mine = tile0 * 8 < n_out;
    auto stage = [&](int h) {
        uint2* d = sm + (h & 1) * kStage<G>;
        const int s0 = h * 2 * kHalf;
        for (int x = threadIdx.x; x < G * 2 * 2 * kHalf * 32 / 2; x += 256) {
            const int l2 = x % 16, st = (x / 16) % (2 * kHalf), pl = (x / (16 * 2 * kHalf)) & 1,
                      g = x / (32 * 2 * kHalf);
            if (g < nw)
                cp16(d + ((g * 2 + pl) * 2 * kHalf + st) * 32 + 2 * l2,
                     frag + ((int64_t)((w0 + g) * 2 + pl) * ns + s0 + st) * 32 + 2 * l2);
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
            const uint2* d = sm + half * kStage<G>;
            if (mine)
#pragma unroll
                for (int i = 0; i < kHalf; ++i) {
                    const int ib = half * kHalf + i;
                    uint32_t b[NT][4];
                    float2 sc[NT], sh[NT], mn[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        F::codes(cur, j, ib, b[j]);
                        scales<F, NT>(cur, j, ib, sc[j], sh[j]);
                        mn[j] = F::min(cur, j, ib);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (g >= nw) break;
                        uint32_t a[2][4];
#pragma unroll
                        for (int st = 0; st < 2; ++st) {
                            const uint2 p0 = d[((g * 2) * 2 * kHalf + 2 * i + st) * 32 + lane];
                            const uint2 p1 = d[((g * 2 + 1) * 2 * kHalf + 2 * i + st) * 32 + lane];
                            a[st][0] = p0.x, a[st][1] = p1.x, a[st][2] = p0.y, a[st][3] = p1.y;
                        }
                        float sx[4] = {};
                        if constexpr (F::kMin) {
                            const float* sg = sums + ((int64_t)(w0 + g) * (K / 32) + sb * 8 + ib) * 16 + (lane >> 2);
                            sx[0] = sx[1] = __ldg(sg);
                            sx[2] = sx[3] = __ldg(sg + 8);
                        }
                        block_sums<F, NT>(a, b, sc, sh, mn, sx, acc[g]);
                    }
                }
            __syncthreads();
        }
        if (sb + 1 < nsb) cur = nxt;
    }
    if (!mine) return;
    const int n = lane >> 2, c = lane & 3;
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

template <class F, int G>
void launch(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st,
            const char* what, float* sums = nullptr) {
    constexpr int NT = 2;
    if (rows % 16 != 0 || K % 256 != 0 || nwin < 1) throw std::runtime_error(std::string(what) + ": bad shape");
    if (F::kMin != (sums != nullptr)) throw std::runtime_error(std::string(what) + ": activation sums mismatch");
    if (F::kMin) act_sums_h(frag, nwin, K, sums, st);
    static bool sized = false;
    if (!sized) {
        cudaFuncSetAttribute(k_mmh<F, NT, G, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem<G>);
        cudaFuncSetAttribute(k_mmh<F, NT, G, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem<G>);
        sized = true;
    }
    const int64_t tiles = rows / 8, per = (int64_t)kWarps * NT;
    const unsigned tile_blocks = (unsigned)((tiles + per - 1) / per), window_blocks = (unsigned)((nwin + G - 1) / G);
    // blocks run in x order: windows first, those running together read the same weight tiles, so a large matrix comes
    // from memory about once a call instead of once a window group (Muse Glimmer's, from 27M weights); Qwen4's, up to
    // 25M, run 2 to 4% faster tiles first
    if (rows * K > (25 << 20))
        k_mmh<F, NT, G, true><<<dim3(window_blocks, tile_blocks), 256, kSmem<G>, st>>>(W, rows, K, frag, nwin, sums, y);
    else
        k_mmh<F, NT, G, false>
            <<<dim3(tile_blocks, window_blocks), 256, kSmem<G>, st>>>(W, rows, K, frag, nwin, sums, y);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace q4::hgemm
