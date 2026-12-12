#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

#include "hcmix.cuh"
#include "int8mm.cuh"

namespace q4 {
namespace {

namespace cg = cooperative_groups;
constexpr int NE = 2048, HC = 4, HCD = NE * HC, LR = 256, LS = LR / 16;
// down: row tiles of RT, K in BC block chunks (two per stream) of 8 warps, AS steps of 16 per warp; part row stride PS
constexpr int RT = 32, BC = 8, AS = HCD / BC / 8 / 16, PS = 512;
constexpr float EPS = 1e-6f;

__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ uint32_t bf16_round(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
// two values as bf16 pairs: hi = round(v), lo = round(v - hi)
__device__ __forceinline__ void split2(float v0, float v1, uint32_t& hi, uint32_t& lo) {
    const uint32_t h0 = bf16_round(v0), h1 = bf16_round(v1);
    hi = h0 | (h1 << 16);
    lo = bf16_round(v0 - __uint_as_float(h0 << 16)) | (bf16_round(v1 - __uint_as_float(h1 << 16)) << 16);
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Args {
    float* res;
    const float* norm;
    const uint16_t* down;
    int rows;
    const uint16_t* up;
    int T;
    float* rinv;
    float* part;
    uint4* lf;
    float* lo_inj;
    float* mixed;
    HcProj proj;
    HcMoeSum moe;
};

__device__ __forceinline__ uint4 frag4(float x0, float x1, float x2, float x3) {
    uint32_t h0, l0, h1, l1;
    split2(x0, x1, h0, l0);
    split2(x2, x3, h1, l1);
    return make_uint4(h0, h1, l0, l1);
}

// Weights are the A operand (16 rows), tokens the B operand (8 per tile). Within each 16-wide K step a lane takes the
// 4 consecutive values at 4c, so one 8-byte load per row and one 16-byte activation load serve the whole fragment.
// PRE: first the projection y = proj.w . proj.x (IQ4_XS, NE rows) and its write into the streams,
// res[t][s][i] += 2 sigmoid(inj[t][s] / 4) y[t][i], a block per 8-row tile with its 8 warps over K; the first down
// unit's weights are requested before the barrier that follows.
// PRE 0: the mix alone; 1: the projection first (HcProj, IQ4_XS); 3: the same IQ4_NL; 2: the MoE sum first
// (HcMoeSum). ROUNDS: on a GPU with fewer than 64 blocks a block takes its four tile slots again until all are done.
template <int NT, int PRE, bool ROUNDS = false>
__global__ void __launch_bounds__(256, 1) k_hc_mix(Args a) {
    cg::grid_group grid = cg::this_grid();
    __shared__ float red[8][NT][2][4][32];
    __shared__ float gate[2][HC][16][NT * 8];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int rtiles = (a.rows + RT - 1) / RT, aunits = rtiles * BC;
    if (PRE == 2) {
        const int nslot = *a.moe.count - 1;
        for (int i = blockIdx.x * 256 + threadIdx.x; i < a.T * NE; i += gridDim.x * 256) {
            const int t = i / NE, e = i % NE;
            float y = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                y += a.moe.topw[t * 8 + k] * a.moe.down[((int64_t)a.moe.slot_of[t * 8 + k] * 16 + t) * NE + e];
            y += a.moe.shw[t] * a.moe.down[((int64_t)nslot * 16 + t) * NE + e];
#pragma unroll
            for (int s = 0; s < HC; ++s)
                a.res[(int64_t)t * HCD + s * NE + e] +=
                    2.0f * sigm(a.moe.inj[(int64_t)t * a.moe.inj_stride + s] * (1.0f / HC)) * y;
        }
    }
    if (PRE == 1 || PRE == 3) {
        using PF = std::conditional_t<PRE == 3, i8::Iq4NlFmt, i8::Iq4Fmt>;
        // block b's tiles are b, b + grid, ...; warp w takes half w & 1 of K of tile slot w >> 1, so all of a block's
        // tiles stream at once (4 slots: 256 tiles over at least 64 blocks)
        const int nsb = a.proj.K / 256, slot = w >> 1, half = w & 1;
        float (&pr)[8][4][32] = *reinterpret_cast<float (*)[8][4][32]>(&red[0][0][0][0][0]);
        if constexpr (ROUNDS) {
            for (int rd = 0; rd * 4 * (int)gridDim.x < NE / 8; ++rd) {
                const int tile = blockIdx.x + (slot + 4 * rd) * gridDim.x;
                float acc[1][4] = {};
                if (tile < NE / 8)
                    i8::tile_sums<PF, 1, (NT > 1)>(a.proj.w, tile, nsb, half * nsb / 2, (half + 1) * nsb / 2,
                                                   a.proj.frag, a.proj.scale, a.proj.K / 32, lane, acc);
#pragma unroll
                for (int u = 0; u < 4; ++u) pr[w][u][lane] = acc[0][u];
                __syncthreads();
                for (int o = threadIdx.x; o < 4 * 8 * a.T; o += 256) {
                    const int sl = o / (8 * a.T), r = o % 8, t = (o / 8) % a.T;
                    const int tl = blockIdx.x + (sl + 4 * rd) * gridDim.x;
                    if (tl >= NE / 8) continue;
                    const int ln = 4 * (t & 7) + r / 2, u = (r & 1) + (t >= 8 ? 2 : 0);
                    const float y = pr[2 * sl][u][ln] + pr[2 * sl + 1][u][ln];
#pragma unroll
                    for (int s = 0; s < HC; ++s)
                        a.res[(int64_t)t * HCD + s * NE + tl * 8 + r] +=
                            2.0f * sigm(a.proj.inj[(int64_t)t * a.proj.inj_stride + s] * (1.0f / HC)) * y;
                }
                __syncthreads();
            }
        } else {
            const int tile = blockIdx.x + slot * gridDim.x;
            float acc[1][4] = {};
            if (tile < NE / 8)
                i8::tile_sums<PF, 1, (NT > 1)>(a.proj.w, tile, nsb, half * nsb / 2, (half + 1) * nsb / 2, a.proj.frag,
                                               a.proj.scale, a.proj.K / 32, lane, acc);
#pragma unroll
            for (int u = 0; u < 4; ++u) pr[w][u][lane] = acc[0][u];
            __syncthreads();
            for (int o = threadIdx.x; o < 4 * 8 * a.T; o += 256) {
                const int sl = o / (8 * a.T), r = o % 8, t = (o / 8) % a.T, tl = blockIdx.x + sl * gridDim.x;
                if (tl >= NE / 8) continue;
                const int ln = 4 * (t & 7) + r / 2, u = (r & 1) + (t >= 8 ? 2 : 0);
                const float y = pr[2 * sl][u][ln] + pr[2 * sl + 1][u][ln];
#pragma unroll
                for (int s = 0; s < HC; ++s)
                    a.res[(int64_t)t * HCD + s * NE + tl * 8 + r] +=
                        2.0f * sigm(a.proj.inj[(int64_t)t * a.proj.inj_stride + s] * (1.0f / HC)) * y;
            }
            __syncthreads();
        }
    }
    // A: the down/inject projection of res * norm, block unit = 32 rows x 1024 K (half a stream); idle warps take the
    // inverse RMS of each (token, stream)
    uint2 wt[2][2][AS];
    auto load_down = [&](int bu) {
        const int tile = bu % rtiles, k0 = (bu / rtiles) * (HCD / BC) + w * (HCD / BC / 8);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int row = tile * RT + 16 * h + 8 * e + g;
                const uint2* wp = reinterpret_cast<const uint2*>(a.down + (int64_t)row * HCD + k0 + 4 * c);
#pragma unroll
                for (int s = 0; s < AS; ++s) wt[h][e][s] = row < a.rows ? __ldg(wp + 4 * s) : make_uint2(0, 0);
            }
    };
    if (PRE != 0) {
        if ((int)blockIdx.x < aunits) load_down(blockIdx.x);
        grid.sync();
    }
    for (int bu = blockIdx.x; bu < aunits; bu += gridDim.x) {
        const int tile = bu % rtiles, bc = bu / rtiles, k0 = bc * (HCD / BC) + w * (HCD / BC / 8);
        if (PRE == 0 || bu != (int)blockIdx.x) load_down(bu);
        {
            const int64_t lines = (int64_t)HCD * LR * 2 / 128, per = (lines + aunits * 256 - 1) / (aunits * 256);
            const char* up = reinterpret_cast<const char*>(a.up);
            for (int64_t i = ((int64_t)bu * 256 + threadIdx.x) * per, e = i + per; i < e && i < lines; ++i)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(up + i * 128));
        }
        float acc[NT][2][4] = {};
#pragma unroll
        for (int s = 0; s < AS; ++s) {
            const int k = k0 + 16 * s + 4 * c;
            const float4 nw = *reinterpret_cast<const float4*>(a.norm + k);
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                const int t = tt * 8 + g;
                float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < a.T) x = *reinterpret_cast<const float4*>(a.res + (int64_t)t * HCD + k);
                const uint4 f = frag4(x.x * nw.x, x.y * nw.y, x.z * nw.z, x.w * nw.w);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t A[4] = {wt[h][0][s].x, wt[h][1][s].x, wt[h][0][s].y, wt[h][1][s].y};
                    mma_bf16(acc[tt][h], A, f.x, f.y);
                    mma_bf16(acc[tt][h], A, f.z, f.w);
                }
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) red[w][tt][h][q][lane] = acc[tt][h][q];
        __syncthreads();
        for (int o = threadIdx.x; o < NT * 8 * RT; o += 256) {
            const int rr = o % RT, t = o / RT, h = rr / 16, r16 = rr % 16;
            const int q = (r16 >= 8 ? 2 : 0) + (t & 1), ln = 4 * (r16 % 8) + ((t % 8) >> 1);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += red[j][t / 8][h][q][ln];
            if (t < a.T && tile * RT + rr < a.rows) a.part[((int64_t)bc * 16 + t) * PS + tile * RT + rr] = sum;
        }
        __syncthreads();
    }
    {
        const int gw = (gridDim.x - 1 - blockIdx.x) * 8 + w;
        for (int u = gw; u < a.T * HC; u += gridDim.x * 8) {
            const float4* x = reinterpret_cast<const float4*>(a.res + (int64_t)u * NE);
            float ss = 0.0f;
#pragma unroll 4
            for (int i = lane; i < NE / 4; i += 32) {
                const float4 v = x[i];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) a.rinv[u] = rsqrtf(ss / NE + EPS);
        }
    }
    grid.sync();
    // B: the partials added in order with each stream's inverse RMS; silu(lo / 4) as fragments and to lo_inj, the
    // inject logits to lo_inj
    {
        const int quads = (a.rows + 3) / 4, items = NT * 8 * quads;
        for (int i = blockIdx.x * 256 + threadIdx.x; i < items; i += gridDim.x * 256) {
            const int q = i % quads, t = i / quads, r = 4 * q;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (t < a.T) {
#pragma unroll
                for (int bc = 0; bc < BC; ++bc) {
                    const float sc = a.rinv[t * HC + bc / (BC / HC)];
                    const float4 p = *reinterpret_cast<const float4*>(a.part + ((int64_t)bc * 16 + t) * PS + r);
                    v[0] += sc * p.x;
                    v[1] += sc * p.y;
                    v[2] += sc * p.z;
                    v[3] += sc * p.w;
                }
                if (r < LR)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = v[j] * (1.0f / HC);
                        v[j] = x * sigm(x);
                    }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (r + j < a.rows) a.lo_inj[(int64_t)t * a.rows + r + j] = v[j];
            }
            if (r < LR)
                a.lf[((int64_t)(t >> 3) * LS + q / 4) * 32 + 4 * (t & 7) + q % 4] = frag4(v[0], v[1], v[2], v[3]);
        }
    }
    grid.sync();
    // C: up (K = 256), warp = 16 positions of one stream, block = 2 position tiles x 4 streams; then the mix
    for (int bp = blockIdx.x; bp < NE / 32; bp += gridDim.x) {
        const int j = w & 3, i0 = bp * 32 + (w >> 2) * 16;
        uint2 wt[2][LS];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2* wp = reinterpret_cast<const uint2*>(a.up + ((int64_t)j * NE + i0 + 8 * e + g) * LR + 4 * c);
#pragma unroll
            for (int s = 0; s < LS; ++s) wt[e][s] = __ldg(wp + 4 * s);
        }
        float acc[NT][4] = {};
#pragma unroll
        for (int s = 0; s < LS; ++s) {
            const uint32_t A[4] = {wt[0][s].x, wt[1][s].x, wt[0][s].y, wt[1][s].y};
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                const uint4 f = a.lf[((int64_t)tt * LS + s) * 32 + lane];
                mma_bf16(acc[tt], A, f.x, f.y);
                mma_bf16(acc[tt], A, f.z, f.w);
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int q = 0; q < 4; ++q) gate[w >> 2][j][g + 8 * (q >> 1)][tt * 8 + 2 * c + (q & 1)] = sigm(acc[tt][q]);
        __syncthreads();
        for (int o = threadIdx.x; o < 32 * a.T; o += 256) {
            const int p = o % 32, t = o / 32, i = bp * 32 + p;
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const int k = s * NE + i;
                m += a.res[(int64_t)t * HCD + k] * a.norm[k] * a.rinv[t * HC + s] * gate[p / 16][s][p % 16][t];
            }
            a.mixed[(int64_t)t * NE + i] = m * (1.0f / HC);
        }
        __syncthreads();
    }
}

// The mix over a prompt chunk of T tokens (a multiple of 16): the phases of k_hc_mix<2, 0>, each block's weights
// loaded once per unit and applied to every 16-token group in turn, so every token's numbers are k_hc_mix's
struct ChunkArgs {
    const float* res;
    const float* norm;
    const uint16_t* down;
    int rows;
    const uint16_t* up;
    int T;
    float* rinv;  // [T][4]
    float* part;  // [K chunk][T][PS]
    uint4* lf;    // [T / 8][LS][32]
    float* lo_inj;
    float* mixed;
};

// the mix over a prompt chunk in three launches, each 16-token group's arithmetic as k_hc_mix's (bit-equal): A, a block
// per (down unit, GPB groups) with the unit's weights in registers; the inverse RMS a warp per (token, stream); B per
// (token, 4 rows); C a block per (32 positions, GPB groups)
constexpr int GPB = 4;
__global__ void __launch_bounds__(256) k_hcc_down(ChunkArgs a) {
    constexpr int NT = 2;
    __shared__ float red[8][NT][2][4][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int rtiles = (a.rows + RT - 1) / RT, bu = blockIdx.x, tile = bu % rtiles, bc = bu / rtiles;
    const int k0 = bc * (HCD / BC) + w * (HCD / BC / 8);
    uint2 wt[2][2][AS];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int row = tile * RT + 16 * h + 8 * e + g;
            const uint2* wp = reinterpret_cast<const uint2*>(a.down + (int64_t)row * HCD + k0 + 4 * c);
#pragma unroll
            for (int s = 0; s < AS; ++s) wt[h][e][s] = row < a.rows ? __ldg(wp + 4 * s) : make_uint2(0, 0);
        }
    for (int gr = blockIdx.y * GPB; gr < min((int)(blockIdx.y + 1) * GPB, a.T / 16); ++gr) {
        const float* res = a.res + (int64_t)gr * 16 * HCD;
        float acc[NT][2][4] = {};
#pragma unroll
        for (int s = 0; s < AS; ++s) {
            const int k = k0 + 16 * s + 4 * c;
            const float4 nw = *reinterpret_cast<const float4*>(a.norm + k);
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                const float4 x = *reinterpret_cast<const float4*>(res + (int64_t)(tt * 8 + g) * HCD + k);
                const uint4 f = frag4(x.x * nw.x, x.y * nw.y, x.z * nw.z, x.w * nw.w);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t A[4] = {wt[h][0][s].x, wt[h][1][s].x, wt[h][0][s].y, wt[h][1][s].y};
                    mma_bf16(acc[tt][h], A, f.x, f.y);
                    mma_bf16(acc[tt][h], A, f.z, f.w);
                }
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) red[w][tt][h][q][lane] = acc[tt][h][q];
        __syncthreads();
        for (int o = threadIdx.x; o < NT * 8 * RT; o += 256) {
            const int rr = o % RT, t = o / RT, h = rr / 16, r16 = rr % 16;
            const int q = (r16 >= 8 ? 2 : 0) + (t & 1), ln = 4 * (r16 % 8) + ((t % 8) >> 1);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += red[j][t / 8][h][q][ln];
            if (tile * RT + rr < a.rows) a.part[((int64_t)bc * a.T + gr * 16 + t) * PS + tile * RT + rr] = sum;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_hcc_rms(ChunkArgs a) {
    const int u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= a.T * HC) return;
    const float4* x = reinterpret_cast<const float4*>(a.res + (int64_t)u * NE);
    float ss = 0.0f;
#pragma unroll 4
    for (int i = lane; i < NE / 4; i += 32) {
        const float4 v = x[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) a.rinv[u] = rsqrtf(ss / NE + EPS);
}

__global__ void __launch_bounds__(256) k_hcc_lo(ChunkArgs a) {
    const int quads = (a.rows + 3) / 4, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= a.T * quads) return;
    const int q = i % quads, t = i / quads, r = 4 * q;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int bc = 0; bc < BC; ++bc) {
        const float sc = a.rinv[t * HC + bc / (BC / HC)];
        const float4 p = *reinterpret_cast<const float4*>(a.part + ((int64_t)bc * a.T + t) * PS + r);
        v[0] += sc * p.x;
        v[1] += sc * p.y;
        v[2] += sc * p.z;
        v[3] += sc * p.w;
    }
    if (r < LR)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = v[j] * (1.0f / HC);
            v[j] = x * sigm(x);
        }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (r + j < a.rows) a.lo_inj[(int64_t)t * a.rows + r + j] = v[j];
    if (r < LR) a.lf[((int64_t)(t >> 3) * LS + q / 4) * 32 + 4 * (t & 7) + q % 4] = frag4(v[0], v[1], v[2], v[3]);
}

__global__ void __launch_bounds__(256) k_hcc_up(ChunkArgs a) {
    constexpr int NT = 2;
    __shared__ float gate[2][HC][16][NT * 8];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3, bp = blockIdx.x;
    const int j = w & 3, i0 = bp * 32 + (w >> 2) * 16;
    uint2 upw[2][LS];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const uint2* wp = reinterpret_cast<const uint2*>(a.up + ((int64_t)j * NE + i0 + 8 * e + g) * LR + 4 * c);
#pragma unroll
        for (int s = 0; s < LS; ++s) upw[e][s] = __ldg(wp + 4 * s);
    }
    for (int gr = blockIdx.y * GPB; gr < min((int)(blockIdx.y + 1) * GPB, a.T / 16); ++gr) {
        float acc[NT][4] = {};
#pragma unroll
        for (int s = 0; s < LS; ++s) {
            const uint32_t A[4] = {upw[0][s].x, upw[1][s].x, upw[0][s].y, upw[1][s].y};
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                const uint4 f = a.lf[((int64_t)(gr * 2 + tt) * LS + s) * 32 + lane];
                mma_bf16(acc[tt], A, f.x, f.y);
                mma_bf16(acc[tt], A, f.z, f.w);
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int q = 0; q < 4; ++q) gate[w >> 2][j][g + 8 * (q >> 1)][tt * 8 + 2 * c + (q & 1)] = sigm(acc[tt][q]);
        __syncthreads();
        for (int o = threadIdx.x; o < 32 * 16; o += 256) {
            const int p = o % 32, tl = o / 32, t = gr * 16 + tl, i = bp * 32 + p;
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const int k = s * NE + i;
                m += a.res[(int64_t)t * HCD + k] * a.norm[k] * a.rinv[t * HC + s] * gate[p / 16][s][p % 16][tl];
            }
            a.mixed[(int64_t)t * NE + i] = m * (1.0f / HC);
        }
        __syncthreads();
    }
}

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("hcmix ") + w + ": " + cudaGetErrorString(e));
}

}  // namespace

HcScratch hc_alloc() {
    HcScratch s;
    if (cudaMalloc(&s.rinv, 16 * HC * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.part, (size_t)BC * 16 * PS * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.lf, 2ull * (LR / 16) * 32 * sizeof(uint4)) != cudaSuccess)
        throw std::runtime_error("hc_alloc: out of VRAM");
    return s;
}

void hc_free(HcScratch& s) {
    cudaFree(s.rinv);
    cudaFree(s.part);
    cudaFree(s.lf);
    s = HcScratch{};
}

void hc_mix(float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T, HcScratch& s,
            float* lo_inj, float* mixed, const HcProj* proj, const HcMoeSum* moe, cudaStream_t st) {
    if (proj != nullptr && moe != nullptr) throw std::runtime_error("hc_mix: a projection or a MoE sum, not both");
    if (T < 1 || T > 16 || down_rows > 512) throw std::runtime_error("hc_mix: bad shape");
    if (proj != nullptr && (proj->K % 512 != 0 || proj->K < 2048))
        throw std::runtime_error("hc_mix: the projection's K must be a multiple of 512, at least 2048");
    static int grid[8] = {};
    static void* chosen[8] = {};
    const int nt = T > 8 ? 1 : 0;
    const int v = nt + (proj != nullptr ? (proj->nl ? 6 : 2) : moe != nullptr ? 4 : 0);
    void* const fns[8] = {(void*)k_hc_mix<1, 0>, (void*)k_hc_mix<2, 0>, (void*)k_hc_mix<1, 1>, (void*)k_hc_mix<2, 1>,
                          (void*)k_hc_mix<1, 2>, (void*)k_hc_mix<2, 2>, (void*)k_hc_mix<1, 3>, (void*)k_hc_mix<2, 3>};
    void* const rounds[8] = {nullptr, nullptr, (void*)k_hc_mix<1, 1, true>, (void*)k_hc_mix<2, 1, true>,
                             nullptr, nullptr, (void*)k_hc_mix<1, 3, true>, (void*)k_hc_mix<2, 3, true>};
    if (grid[v] == 0) {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        chosen[v] = fns[v];
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, chosen[v], 256, 0);
        if (proj != nullptr && sms * per * 4 < NE / 8) {
            chosen[v] = rounds[v];
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, chosen[v], 256, 0);
        }
        grid[v] = sms * per;
        if (grid[v] < 1) throw std::runtime_error("hc_mix: no block fits on this GPU");
    }
    void* fn = chosen[v];
    Args a{res,
           norm,
           down,
           down_rows,
           up,
           T,
           s.rinv,
           s.part,
           s.lf,
           lo_inj,
           mixed,
           proj ? *proj : HcProj{},
           moe ? *moe : HcMoeSum{}};
    void* args[] = {&a};
    if (cudaLaunchCooperativeKernel(fn, grid[v], 256, args, 0, st) != cudaSuccess) check("launch");
    check("hc_mix");
}

HcChunkScratch hc_chunk_alloc(int max_tokens) {
    HcChunkScratch s;
    s.max_tokens = max_tokens;
    if (cudaMalloc(&s.rinv, (size_t)max_tokens * HC * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.part, (size_t)BC * max_tokens * PS * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.lf, (size_t)max_tokens / 8 * LS * 32 * sizeof(uint4)) != cudaSuccess)
        throw std::runtime_error("hc_chunk_alloc: out of VRAM");
    return s;
}

void hc_chunk_free(HcChunkScratch& s) {
    cudaFree(s.rinv);
    cudaFree(s.part);
    cudaFree(s.lf);
    s = HcChunkScratch{};
}

void hc_mix_chunk(const float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T,
                  HcChunkScratch& s, float* lo_inj, float* mixed, cudaStream_t st) {
    if (T < 16 || T % 16 != 0 || T > s.max_tokens || down_rows > 512)
        throw std::runtime_error("hc_mix_chunk: bad shape");
    ChunkArgs a{res, norm, down, down_rows, up, T, s.rinv, s.part, s.lf, lo_inj, mixed};
    const int groups = (T / 16 + GPB - 1) / GPB, units = (down_rows + RT - 1) / RT * BC;
    k_hcc_down<<<dim3(units, groups), 256, 0, st>>>(a);
    k_hcc_rms<<<(T * HC + 7) / 8, 256, 0, st>>>(a);
    k_hcc_lo<<<(T * ((down_rows + 3) / 4) + 255) / 256, 256, 0, st>>>(a);
    k_hcc_up<<<dim3(NE / 32, groups), 256, 0, st>>>(a);
    check("hc_mix_chunk");
}

}  // namespace q4
