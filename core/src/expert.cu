// The experts of a prompt chunk's MoE phase in one launch, on the fp16 tensor cores (equal to the window path up to
// rounding): a cluster of four blocks per slot, a slot being up to 16 of the chunk's tokens routed to one expert. Each
// block computes a quarter of the expert's gate and up rows for the slot's tokens (from the chunk's fp16 windows), its
// quarter of silu(gate) * up as fp16 fragments, and after the cluster has swapped those quarters through distributed
// shared memory, a quarter of the down rows. (Decode windows keep the exact three-launch path in moe.cu.)
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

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
    const uint2* xh;   // the chunk's fp16 windows back to back (prep_h)
    const int* mat;    // per slot its expert,
    const int* count;  // (slots in use)
    const int* ntok;   // its tokens (1..16),
    const int* tok;    // their indices in the chunk (16 a slot)
    const int* pair;   // and their output rows
    float* out;        // [pair][kHidden]
};

// lane (n, c)'s tokens n and n + 8 of the slot, taken from the chunk's windows (a slot short of 16 repeats its last)
struct Gather {
    const uint2 *f0, *f1;
    __device__ void load(int s, uint2& p0, uint2& p1) const {
        p0 = __ldg(f0 + s * 32);
        p1 = __ldg(f1 + s * 32);
    }
};
__device__ __forceinline__ Gather gather(const Args& a, int slot, int nt, int lane) {
    Gather g;
    for (int h = 0; h < 2; ++h) {
        const int i = a.tok[slot * 16 + min((lane >> 2) + 8 * h, nt - 1)];
        const int w = i >> 4, t = i & 15;
        const uint2* f = a.xh + ((int64_t)w * 2 + (t >> 3)) * kNsH * 32 + 4 * (t & 7) + (lane & 3);
        (h == 0 ? g.f0 : g.f1) = f;
    }
    return g;
}

// the down activations in shared memory, [plane][16-step][lane]
struct Shared {
    const uint2 *f0, *f1;
    __device__ void load(int s, uint2& p0, uint2& p1) const {
        p0 = f0[s * 32];
        p1 = f1[s * 32];
    }
};

template <class F>
__global__ void __cluster_dims__(kC, 1, 1) __launch_bounds__(32 * kWarps, 2) k_expert(Args a) {
    __shared__ float gu[16][kGuRows];                   // [token][gate 128 | up 128]
    __shared__ __align__(16) uint2 act[2 * kNsF * 32];  // the down activations, both token planes
    cg::cluster_group cl = cg::this_cluster();
    const int c = (int)cl.block_rank(), slot = blockIdx.x / kC;
    if (slot >= *a.count) return;  // the whole cluster leaves together
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, q = lane & 3;
    const int64_t mat = a.mat[slot];
    const int T = a.ntok[slot];
    // gate rows [c * 128, +128) and up rows [512 + c * 128, +128): 32 tiles, four a warp in two passes
    {
        constexpr int NT = 2;
        const Gather g = gather(a, slot, T, lane);
        for (int pass = 0; pass < 2; ++pass) {
            const int t0 = warp * 4 + pass * NT;  // of the block's 32 tiles: 0..15 gate, 16..31 up
            const int64_t tile0 =
                mat * (2 * kExpertFF / 8) + (t0 < 16 ? c * 16 + t0 : kExpertFF / 8 + c * 16 + t0 - 16);
            float acc[NT][4] = {};
            hgemm::tile_sums_h<F, NT>(a.gate_up, tile0, kHidden / 256, g, lane, acc);
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = u < 2 ? n : n + 8, row = (t0 + j) * 8 + 2 * q + (u & 1);
                    gu[t][row] = acc[j][u];
                }
        }
    }
    __syncthreads();
    // silu(gate) * up of this block's positions [c * 128, +128) for all 16 token slots (zeros past T) as fp16: a
    // thread per (token, 4 positions), at its 16-step and lane column
    for (int i = threadIdx.x; i < 16 * (kGuRows / 2) / 4; i += blockDim.x) {
        const int t = i / (kGuRows / 8), pos = 4 * (i % (kGuRows / 8));
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float g = gu[t][pos + k], up = gu[t][kGuRows / 2 + pos + k];
            v[k] = t < T ? g / (1.0f + expf(-g)) * up : 0.0f;
        }
        const int s = c * kNsC + pos / 16, cc = (pos % 16) / 4;
        act[((t >> 3) * kNsF + s) * 32 + 4 * (t & 7) + cc] = make_uint2(hgemm::h2(v[0], v[1]), hgemm::h2(v[2], v[3]));
    }
    cl.sync();
    // the other blocks' quarters: per token plane kNsC 16-steps of 32 lanes
    for (int r = 1; r < kC; ++r) {
        const int src = (c + r) % kC;
        const uint2* ra = cl.map_shared_rank(act, src);
        for (int i = threadIdx.x; i < 2 * kNsC * 32; i += blockDim.x) {
            const int plane = i / (kNsC * 32), o = (plane * kNsF + src * kNsC) * 32 + i % (kNsC * 32);
            act[o] = ra[o];
        }
    }
    cl.sync();  // no block's shared memory is read after this
    // down rows [c * 512, +512): 64 tiles, eight a warp in four passes
    const Shared sh{act + lane, act + kNsF * 32 + lane};
    for (int pass = 0; pass < 4; ++pass) {
        constexpr int NT = 2;
        const int t0 = warp * 8 + pass * NT;
        const int64_t tile0 = mat * (kHidden / 8) + c * (kDnRows / 8) + t0;
        float acc[NT][4] = {};
        hgemm::tile_sums_h<F, NT>(a.down, tile0, kExpertFF / 256, sh, lane, acc);
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = u < 2 ? n : n + 8;
                const int row = c * kDnRows + (t0 + j) * 8 + 2 * q + (u & 1);
                if (t < T) a.out[(int64_t)a.pair[slot * 16 + t] * kHidden + row] = acc[j][u];
            }
    }
}

}  // namespace

void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, cudaStream_t st) {
    const Args a{w.gate_up, w.down, xh, mat, count, ntok, tok, pair, out};
    if (w.nl)
        k_expert<hgemm::HIq4Nl><<<max_slots * kC, 32 * kWarps, 0, st>>>(a);
    else
        k_expert<hgemm::HIq4><<<max_slots * kC, 32 * kWarps, 0, st>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("experts_chunk: ") + cudaGetErrorString(e));
}

}  // namespace q4
