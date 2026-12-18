// The experts of a prompt chunk's MoE phase in one launch, on the fp16 tensor cores (equal to the window path up to
// rounding): a cluster of four blocks per slot, a slot being up to kSlot of the chunk's tokens routed to one expert, as
// one or two 16-token tiles that share each decoded weight fragment. Each block computes a quarter of the expert's gate
// and up rows for the slot's tokens (from the chunk's fp16 windows), its quarter of silu(gate) * up as fp16 fragments,
// and after the cluster has swapped those quarters through distributed shared memory, a quarter of the down rows.
// (Decode windows keep the exact three-launch path in moe.cu.)
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kfmt.cuh"
#include "mmh.cuh"
#include "moe.cuh"

namespace q4 {
namespace {

namespace cg = cooperative_groups;

constexpr int kC = 4, kWarps = 8;                          // blocks a cluster, warps a block
constexpr int kGuRows = 2 * kExpertFF / kC;                // gate and up rows a block: 128 + 128
constexpr int kDnRows = kHidden / kC;                      // down rows a block
constexpr int kNsH = kHidden / 16, kNsF = kExpertFF / 16;  // 16-steps of K: 128 (gate, up), 32 (down)
constexpr int kNsC = kNsF / kC;                            // the down activations' 16-steps a block makes

struct Args {
    const uint8_t *gate_up, *down;
    const uint8_t *const *gu_tab, *const *dn_tab;  // per matrix its tiles (null: at mat in gate_up, down)
    const uint4* qf;   // with int8 activations (quantize_chunk of the chunk): their fragments, else null
    const float4* qs;  // and scales
    const uint2* xh;   // the chunk's fp16 windows back to back (prep_h)
    const int* mat;    // per slot its expert (less mat_base: its matrix in gate_up, down),
    const int* count;  // (slots to here)
    const int* first;  // (from here; null: 0)
    int mat_base;
    const int* ntok;  // its tokens (1..kSlot),
    const int* tok;   // their indices in the chunk (kSlot a slot)
    const int* pair;  // and their output rows
    float* out;       // [pair][kHidden]
};

constexpr int kMT = kSlot / 16;  // 16-token tiles a slot

// lane (n, c)'s tokens 16 m + n and 16 m + n + 8 of the slot, taken from the chunk's windows (places past the slot's
// tokens repeat its last)
struct Gather {
    const uint2* f[kMT][2];
    __device__ void load(int m, int s, uint2& p0, uint2& p1) const {
        p0 = __ldg(f[m][0] + s * 32);
        p1 = __ldg(f[m][1] + s * 32);
    }
};
__device__ __forceinline__ Gather gather(const Args& a, int slot, int nt, int lane) {
    Gather g;
    for (int m = 0; m < kMT; ++m)
        for (int h = 0; h < 2; ++h) {
            const int i = a.tok[slot * kSlot + min(16 * m + (lane >> 2) + 8 * h, nt - 1)];
            const int w = i >> 4, t = i & 15;
            g.f[m][h] = a.xh + ((int64_t)w * 2 + (t >> 3)) * kNsH * 32 + 4 * (t & 7) + (lane & 3);
        }
    return g;
}

// the down activations in shared memory, [token plane][16-step][lane], tile m's planes 2 m and 2 m + 1
struct Shared {
    const uint2* f;
    __device__ void load(int m, int s, uint2& p0, uint2& p1) const {
        p0 = f[(2 * m * kNsF + s) * 32];
        p1 = f[((2 * m + 1) * kNsF + s) * 32];
    }
};

// lane (n, c)'s tokens 16 m + n and 16 m + n + 8 of the slot in the chunk's int8 windows (quantize_chunk): their
// fragments, scales and planes
struct Gather8 {
    const uint4* f[kMT][2];
    const float4* s[kMT][2];
    bool hi[kMT][2];
};
constexpr int kNkbH = kHidden / 32;
__device__ __forceinline__ Gather8 gather8(const Args& a, int slot, int nt, int lane) {
    Gather8 g;
    for (int m = 0; m < kMT; ++m)
        for (int h = 0; h < 2; ++h) {
            const int i = a.tok[slot * kSlot + min(16 * m + (lane >> 2) + 8 * h, nt - 1)];
            const int w = i >> 4, t = i & 15;
            g.f[m][h] = a.qf + ((int64_t)w * 2 + (t >> 3)) * kNkbH * 32 + 4 * (t & 7) + (lane & 3);
            g.s[m][h] = a.qs + (int64_t)w * kNkbH * 8 + (t & 7);
            g.hi[m][h] = t >= 8;
        }
    return g;
}

// one warp's NT weight tiles over all of K against MT 16-token tiles of gathered int8 activations (one scale per 32,
// the activations' first term only): rows 2c, 2c + 1 of each tile for tokens n (u < 2) and n + 8, as tile_sums_h
template <class F, int NT, int MT>
__device__ __forceinline__ void tile_sums_q(const uint8_t* __restrict__ W, int64_t tile0, int nsb, const Gather8& g,
                                            int lane, float (&acc)[MT][NT][4]) {
    static_assert(!F::kGroup16, "tile_sums_q: formats with a scale per 32 values");
    typename F::template Slab<NT> cur, nxt;
    F::load(cur, W, tile0, nsb, 0, lane);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) F::load(nxt, W, tile0, nsb, sb + 1, lane);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int kb = sb * 8 + ib;
            int2 bv[NT];
            float2 sw[NT], mn[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                bv[j] = F::codes(cur, j, ib);
                sw[j] = F::scales(cur, j, ib);
                if constexpr (F::kMin) mn[j] = F::mins(cur, j, ib);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 A = __ldg(g.f[m][0] + kb * 32), B = __ldg(g.f[m][1] + kb * 32);
                const float4 sA = __ldg(g.s[m][0] + kb * 8), sB = __ldg(g.s[m][1] + kb * 8);
                const float dA = g.hi[m][0] ? sA.z : sA.x, dB = g.hi[m][1] ? sB.z : sB.x;
                const int a4[4] = {(int)A.x, (int)B.x, (int)A.y, (int)B.y};
                float sxA = 0.0f, sxB = 0.0f;  // the tokens' activation sums over the 32-block, for the minimums
                if constexpr (F::kMin) {
                    constexpr int kOnes = 0x01010101;
                    int so[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                    mma_s8(so, a4, kOnes, kOnes);
                    sxA = (__int_as_float(so[0]) - kMagic) * dA;
                    sxB = (__int_as_float(so[2]) - kMagic) * dB;
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    int c[4] = {kMagicBits, kMagicBits, kMagicBits, kMagicBits};
                    mma_s8(c, a4, bv[j].x, bv[j].y);
                    const float v[4] = {__int_as_float(c[0]) - kMagic, __int_as_float(c[1]) - kMagic,
                                        __int_as_float(c[2]) - kMagic, __int_as_float(c[3]) - kMagic};
                    acc[m][j][0] = fmaf(sw[j].x * dA, v[0], acc[m][j][0]);
                    acc[m][j][1] = fmaf(sw[j].y * dA, v[1], acc[m][j][1]);
                    acc[m][j][2] = fmaf(sw[j].x * dB, v[2], acc[m][j][2]);
                    acc[m][j][3] = fmaf(sw[j].y * dB, v[3], acc[m][j][3]);
                    if constexpr (F::kMin) {
                        acc[m][j][0] = fmaf(-mn[j].x, sxA, acc[m][j][0]);
                        acc[m][j][1] = fmaf(-mn[j].y, sxA, acc[m][j][1]);
                        acc[m][j][2] = fmaf(-mn[j].x, sxB, acc[m][j][2]);
                        acc[m][j][3] = fmaf(-mn[j].y, sxB, acc[m][j][3]);
                    }
                }
            }
        }
        if (sb + 1 < nsb) cur = nxt;
    }
}

// gate rows [c * 128, +128) and up rows [512 + c * 128, +128) for MT tiles of the slot's tokens: 32 weight tiles, four
// a warp in two passes
template <class F, int MT, bool Q>
__device__ __forceinline__ void gate_up(const Args& a, int slot, int T, int c, int64_t mat, float (*gu)[kGuRows]) {
    constexpr int NT = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, q = lane & 3;
    const Gather g = Q ? Gather{} : gather(a, slot, T, lane);
    const Gather8 g8 = Q ? gather8(a, slot, T, lane) : Gather8{};
    for (int pass = 0; pass < 2; ++pass) {
        const int t0 = warp * 4 + pass * NT;  // of the block's 32 tiles: 0..15 gate, 16..31 up
        const int64_t tile0 = (a.gu_tab != nullptr ? 0 : mat * (2 * kExpertFF / 8)) +
                              (t0 < 16 ? c * 16 + t0 : kExpertFF / 8 + c * 16 + t0 - 16);
        float acc[MT][NT][4] = {};
        const uint8_t* W = a.gu_tab != nullptr ? a.gu_tab[mat] : a.gate_up;
        if constexpr (Q)
            tile_sums_q<typename F::I8, NT, MT>(W, tile0, kHidden / 256, g8, lane, acc);
        else
            hgemm::tile_sums_h<F, NT, MT>(W, tile0, kHidden / 256, g, lane, acc);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    gu[16 * m + (u < 2 ? n : n + 8)][(t0 + j) * 8 + 2 * q + (u & 1)] = acc[m][j][u];
    }
}

// down rows [c * 512, +512) for MT tiles: 64 weight tiles, eight a warp in four passes
template <class F, int MT>
__device__ __forceinline__ void down(const Args& a, int slot, int T, int c, int64_t mat, const uint2* act) {
    constexpr int NT = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, q = lane & 3;
    const Shared sh{act + lane};
    for (int pass = 0; pass < 4; ++pass) {
        const int t0 = warp * 8 + pass * NT;
        const int64_t tile0 = (a.dn_tab != nullptr ? 0 : mat * (kHidden / 8)) + c * (kDnRows / 8) + t0;
        float acc[MT][NT][4] = {};
        hgemm::tile_sums_h<F, NT, MT>(a.dn_tab != nullptr ? a.dn_tab[mat] : a.down, tile0, kExpertFF / 256, sh, lane,
                                      acc);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = 16 * m + (u < 2 ? n : n + 8);
                    const int row = c * kDnRows + (t0 + j) * 8 + 2 * q + (u & 1);
                    if (t < T) a.out[(int64_t)a.pair[slot * kSlot + t] * kHidden + row] = acc[m][j][u];
                }
    }
}

template <class F, class FD, bool Q>
__global__ void __cluster_dims__(kC, 1, 1) __launch_bounds__(32 * kWarps, 2) k_expert(Args a) {
    // the gate and up sums [token][gate 128 | up 128], then, once read, the down activations [plane][16-step][lane]
    __shared__ __align__(16) float buf[kSlot * kGuRows];
    // this block's quarter of the down activations: [plane][its 16-steps][lane]
    __shared__ __align__(16) uint2 mine[2 * kMT * kNsC * 32];
    static_assert(sizeof(buf) >= 2 * kMT * kNsF * 32 * sizeof(uint2), "the down activations fit");
    float (*gu)[kGuRows] = reinterpret_cast<float (*)[kGuRows]>(buf);
    uint2* act = reinterpret_cast<uint2*>(buf);
    cg::cluster_group cl = cg::this_cluster();
    const int c = (int)cl.block_rank(), slot = (a.first ? *a.first : 0) + blockIdx.x / kC;
    if (slot >= *a.count) return;  // the whole cluster leaves together
    const int64_t mat = a.mat[slot] - a.mat_base;
    const int T = a.ntok[slot], mt = (T + 15) / 16;
    if (mt == 1)
        gate_up<F, 1, Q>(a, slot, T, c, mat, gu);
    else
        gate_up<F, kMT, Q>(a, slot, T, c, mat, gu);
    __syncthreads();
    // silu(gate) * up of this block's positions [c * 128, +128) for the tiles' token places (zeros past T) as fp16: a
    // thread per (token, 4 positions), at its 16-step and lane column
    for (int i = threadIdx.x; i < 16 * mt * (kGuRows / 2) / 4; i += blockDim.x) {
        const int t = i / (kGuRows / 8), pos = 4 * (i % (kGuRows / 8));
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float g = gu[t][pos + k], up = gu[t][kGuRows / 2 + pos + k];
            v[k] = t < T ? g / (1.0f + expf(-g)) * up : 0.0f;
        }
        mine[((t >> 3) * kNsC + pos / 16) * 32 + 4 * (t & 7) + (pos % 16) / 4] =
            make_uint2(hgemm::h2(v[0], v[1]), hgemm::h2(v[2], v[3]));
    }
    cl.sync();  // every quarter written, and the gate and up sums read
    for (int r = 0; r < kC; ++r) {
        const int src = (c + r) % kC;
        const uint2* ra = cl.map_shared_rank(mine, src);
        for (int i = threadIdx.x; i < 2 * mt * kNsC * 32; i += blockDim.x) {
            const int plane = i / (kNsC * 32), k = i % (kNsC * 32);
            act[(plane * kNsF + src * kNsC) * 32 + k] = ra[plane * kNsC * 32 + k];
        }
    }
    cl.sync();  // no block's shared memory is read by another after this
    if (mt == 1)
        down<FD, 1>(a, slot, T, c, mat, act);
    else
        down<FD, kMT>(a, slot, T, c, mat, act);
}

}  // namespace

namespace {

// k_expert with gate and up in F, down in FD: on the int8 tensor cores when the args carry int8 activations
template <class F, class FD>
void go(const Args& a, int blocks, cudaStream_t st) {
    if constexpr (!F::kGroup16) {
        if (a.qf != nullptr) {
            k_expert<F, FD, true><<<blocks, 32 * kWarps, 0, st>>>(a);
            return;
        }
    } else if (a.qf != nullptr) {
        throw std::runtime_error("experts_chunk: no int8 activations for Q6_K gate and up");
    }
    k_expert<F, FD, false><<<blocks, 32 * kWarps, 0, st>>>(a);
}
// gate and up in format F (gu), down in its own (the same, Q8_0, Q5_K or Q6_K)
template <class F>
void launch_f(const Args& a, XFmt gu, XFmt dn, int blocks, cudaStream_t st) {
    if (dn == gu)
        go<F, F>(a, blocks, st);
    else if (dn == XFmt::Q8)
        go<F, hgemm::HQ8>(a, blocks, st);
    else if (dn == XFmt::Q5K)
        go<F, hgemm::HQ5>(a, blocks, st);
    else if (dn == XFmt::Q6K)
        go<F, hgemm::HQ6>(a, blocks, st);
    else
        throw std::runtime_error("experts_chunk: down in a format the chunk kernel does not pair with gate and up");
}
void launch(const Args& a, XFmt gu, XFmt dn, int blocks, cudaStream_t st) {
    switch (gu) {
        case XFmt::Iq4Xs:
            return launch_f<hgemm::HIq4>(a, gu, dn, blocks, st);
        case XFmt::Iq4Nl:
            return launch_f<hgemm::HIq4Nl>(a, gu, dn, blocks, st);
        case XFmt::Q8:
            return launch_f<hgemm::HQ8>(a, gu, dn, blocks, st);
        case XFmt::Q6K:
            return launch_f<hgemm::HQ6>(a, gu, dn, blocks, st);
        default:
            throw std::runtime_error("experts_chunk: no chunk kernel for gate and up in this format");
    }
}

}  // namespace

void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, const QAct* q, cudaStream_t st) {
    // the routed slots (to count[1]), then the shared expert's (count[1] .. count[0]) from its own weights
    launch(Args{w.gate_up, w.down, w.gu_tab, w.dn_tab, q ? q->frag : nullptr, q ? q->scale : nullptr, xh, mat,
                count + 1, nullptr, 0, ntok, tok, pair, out},
           w.gu, w.dn, max_slots * kC, st);
    launch(Args{w.sh_gate_up, w.sh_down, nullptr, nullptr, q ? q->frag : nullptr, q ? q->scale : nullptr, xh, mat,
                count, count + 1, kExperts, ntok, tok, pair, out},
           w.sh, w.sh, (kMaxChunk / kSlot) * kC, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("experts_chunk: ") + cudaGetErrorString(e));
}

}  // namespace q4
