// The matmul over a prompt chunk on the fp16 tensor cores: the weights' integer codes as fp16 (exact), the windows'
// activations rounded to fp16, each 32-block's sums scaled by its row scales (and offset by its minimums times the
// activation sums) into fp32, as the window kernels do: equal to them up to the activations' rounding.
// A block of 8 warps takes 8 * NT weight tiles (8 rows each) and G 16-token windows; the windows' activations of each
// half super-block pass through shared memory once for all its warps (cp.async, two stages).
//
// Within each 16-wide K step a lane holds 4 consecutive K of one token (activations) and of one weight row: the tiled
// weight formats give lane (n, c) of a 32-block the K 4c..4c+3 and 16+4c..16+4c+3 of row n, so the 32-block is two
// m16n8k16 steps whose K order (slot 2c, 2c+1, 2c+8, 2c+9 <- K 4c..4c+3) is the same for both operands.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "int8mm.cuh"

namespace q4::hgemm {

constexpr int kWarps = 8, kHalf = 4;  // warps a block; 32-blocks a stage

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
// bytes 0, 1 and 2, 3 of w each as an fp16 pair 1024 + byte, less k (exact)
__device__ __forceinline__ void bytes_h2(uint32_t w, unsigned short k, uint32_t& lo, uint32_t& hi) {
    const uint32_t l = __byte_perm(w, 0x64646464u, 0x5140), h = __byte_perm(w, 0x64646464u, 0x5342);
    const __half2 kk = __halves2half2(__ushort_as_half(k), __ushort_as_half(k));
    const __half2 a = __hsub2(*reinterpret_cast<const __half2*>(&l), kk);
    const __half2 b = __hsub2(*reinterpret_cast<const __half2*>(&h), kk);
    lo = *reinterpret_cast<const uint32_t*>(&a);
    hi = *reinterpret_cast<const uint32_t*>(&b);
}
// four signed bytes as two fp16 pairs, exactly (v + 128 over 1024, less 1152)
__device__ __forceinline__ void s8_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    bytes_h2(w ^ 0x80808080u, 0x6480, lo, hi);
}
// four unsigned bytes as two fp16 pairs, exactly
__device__ __forceinline__ void u8_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    bytes_h2(w, 0x6400, lo, hi);
}
constexpr uint32_t kOnesH2 = 0x3C003C00u;

// IQ4_XS: codes(b) gives row lane >> 2's codes of 32-block ib as fp16 pairs (b[0], b[1]: K 4c..4c+3; b[2], b[3]:
// 16+4c..16+4c+3), scale the 32-block scales of rows 2c and 2c + 1 (lane (n, c)'s accumulator rows)
struct HIq4 {
    static constexpr bool kMin = false, kGroup16 = false;
    using I8 = i8::Iq4Fmt;  // the same tiles for the int8 tensor cores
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
// IQ4_NL: as HIq4 with fp16 block scales
struct HIq4Nl {
    static constexpr bool kMin = false, kGroup16 = false;
    using I8 = i8::Iq4NlFmt;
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

// Q8_0: as HIq4Nl with the codes stored as they are
struct HQ8 {
    static constexpr bool kMin = false, kGroup16 = false;
    using I8 = i8::Q8Fmt;
    template <int NT>
    using Slab = i8::Q8Fmt::Slab<NT>;
    template <int NT>
    __device__ __forceinline__ static void load(Slab<NT>& s, const uint8_t* W, int64_t tile0, int nsb, int sb,
                                                int lane) {
        i8::Q8Fmt::load(s, W, tile0, nsb, sb, lane);
    }
    template <int NT>
    __device__ __forceinline__ static void codes(const Slab<NT>& s, int j, int ib, uint32_t (&b)[4]) {
        const int2 q = i8::Q8Fmt::codes(s, j, ib);
        s8_h2((uint32_t)q.x, b[0], b[1]);
        s8_h2((uint32_t)q.y, b[2], b[3]);
    }
    template <int NT>
    __device__ __forceinline__ static float2 scale(const Slab<NT>& s, int j, int ib) {
        return i8::Q8Fmt::scales(s, j, ib);
    }
    template <int NT>
    __device__ __forceinline__ static float2 min(const Slab<NT>&, int, int) {
        return make_float2(0.0f, 0.0f);
    }
};

// one 32-block of NT tiles against one window: its two 16-steps' activations (a[st]) times the codes, scaled per
// row into acc (less the minimums times the activation sums sx, act_sums_h's, when the format has them)
template <class F, int NT>
__device__ __forceinline__ void block_sums(const uint32_t (&a)[2][4], const uint32_t (&b)[NT][4],
                                           const float2 (&sc)[NT], const float2 (&mn)[NT], const float (&sx)[4],
                                           float (&acc)[NT][4]) {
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

// a window's activation sums for the formats with minimums: per 32-block kb the sums of each token's 32 fp16
// activations as the tensor cores form them (two 16-steps against ones), 16 floats (token order) at sums[kb * 16]
void act_sums_h(const uint2* frag, int nwin, int K, float* sums, cudaStream_t st);

// one warp's NT weight tiles over all of K against MT 16-token tiles of activations, act.load(m, s, p0, p1) giving the
// lane's fp16 pair of tile m's 16-step s, token planes 0 and 1: each weight fragment decoded once for the MT tiles
// block_sums for the formats with a scale per 16-step (s16[j][st]) and no minimums
template <int NT>
__device__ __forceinline__ void block_sums16(const uint32_t (&a)[2][4], const uint32_t (&b)[NT][4],
                                             const float2 (&s16)[NT][2], float (&acc)[NT][4]) {
#pragma unroll
    for (int st = 0; st < 2; ++st)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            float p[4] = {};
            mma_f16(p, a[st], b[j][2 * st], b[j][2 * st + 1]);
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[j][u] = fmaf(p[u], (u & 1) ? s16[j][st].y : s16[j][st].x, acc[j][u]);
        }
}

template <class F, int NT, int MT, class A>
__device__ __forceinline__ void tile_sums_h(const uint8_t* __restrict__ W, int64_t tile0, int nsb, const A& act,
                                            int lane, float (&acc)[MT][NT][4]) {
    float sx[MT][4] = {};
    typename F::template Slab<NT> cur, nxt;
    F::load(cur, W, tile0, nsb, 0, lane);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) F::load(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t b[NT][4];
            float2 sc[NT], mn[NT], s16[NT][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                F::codes(cur, j, ib, b[j]);
                if constexpr (F::kGroup16) {
                    s16[j][0] = F::scale16(cur, j, ib, 0);
                    s16[j][1] = F::scale16(cur, j, ib, 1);
                } else {
                    sc[j] = F::scale(cur, j, ib);
                    mn[j] = F::min(cur, j, ib);
                }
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
                if constexpr (F::kGroup16) {
                    block_sums16<NT>(a, b, s16, acc[m]);
                } else {
                    if constexpr (F::kMin) {  // the tokens' activation sums over the 32-block, as act_sums_h forms them
                        float s4[4] = {};
                        mma_f16(s4, a[0], kOnesH2, kOnesH2);
                        mma_f16(s4, a[1], kOnesH2, kOnesH2);
#pragma unroll
                        for (int u = 0; u < 4; ++u) sx[m][u] = s4[u];
                    }
                    block_sums<F, NT>(a, b, sc, mn, sx[m], acc[m]);
                }
            }
        }
        if (sb + 1 < nsb) cur = nxt;
    }
}

// activations: per window, per 16-wide K step s, lane 4 (t & 7) + c holds token t's K 16s + 4c .. +3 as fp16, plane
// t >> 3: frag[(win * 2 + plane) * K / 16 + s][lane] (uint2)
template <int G>
constexpr int kStage = G * 2 * 2 * kHalf * 32;  // uint2 a stage: windows, planes, two 16-steps a 32-block
template <int G>
constexpr int kSmem = 2 * kStage<G> * 8;

// F: as HIq4 (Slab<NT>, load, codes, scale, min, kMin)
template <class F, int NT, int G>
__global__ void __launch_bounds__(256)
    k_mmh(const uint8_t* __restrict__ W, int64_t n_out, int K, const uint2* __restrict__ frag, int nwin,
          const float* __restrict__ sums, float* __restrict__ y) {
    extern __shared__ uint2 sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nsb = K / 256, ns = K / 16, nh = 2 * nsb;
    const int64_t tile0 = ((int64_t)blockIdx.x * kWarps + warp) * NT;
    const int w0 = blockIdx.y * G, nw = min(G, nwin - w0);
    const bool mine = tile0 * 8 < n_out;
    // stage h: [g][plane][step of the half super-block][lane]
    auto stage = [&](int h) {
        uint2* d = sm + (h & 1) * kStage<G>;
        const int s0 = h * 2 * kHalf;
        for (int x = threadIdx.x; x < G * 2 * 2 * kHalf * 32 / 2; x += 256) {  // 16-byte copies: two lanes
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
                    float2 sc[NT], mn[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        F::codes(cur, j, ib, b[j]);
                        sc[j] = F::scale(cur, j, ib);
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
                        block_sums<F, NT>(a, b, sc, mn, sx, acc[g]);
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

// sums: act_sums_h's for the formats with minimums (filled here, nwin * K / 2 floats), else null
template <class F, int G>
void launch(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st,
            const char* what, float* sums = nullptr) {
    constexpr int NT = 2;
    if (rows % 16 != 0 || K % 256 != 0 || nwin < 1) throw std::runtime_error(std::string(what) + ": bad shape");
    if (F::kMin != (sums != nullptr)) throw std::runtime_error(std::string(what) + ": activation sums mismatch");
    if (F::kMin) act_sums_h(frag, nwin, K, sums, st);
    static bool sized = false;
    if (!sized) {
        cudaFuncSetAttribute(k_mmh<F, NT, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem<G>);
        sized = true;
    }
    const int64_t tiles = rows / 8, per = (int64_t)kWarps * NT;
    const dim3 grid((unsigned)((tiles + per - 1) / per), (unsigned)((nwin + G - 1) / G));
    k_mmh<F, NT, G><<<grid, 256, kSmem<G>, st>>>(W, rows, K, frag, nwin, sums, y);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace q4::hgemm
