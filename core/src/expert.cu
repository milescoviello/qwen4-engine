#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mmh.cuh"
#include "moe.cuh"

namespace q4 {
namespace {

namespace cg = cooperative_groups;

constexpr int kC = 4, kWarps = 8;
constexpr int kGuRows = 2 * kExpertFF / kC;
constexpr int kDnRows = kHidden / kC;
constexpr int kNsH = kHidden / 16, kNsF = kExpertFF / 16;
constexpr int kNsC = kNsF / kC;

struct Args {
    const uint8_t *gate_up, *down;
    const uint2* windows;
    const int *slot_expert, *slot_count, *slot_tokens, *token_index, *output_row;
    float* out;
    const uint8_t *const *gate_up_at, *const *down_at;
    uint2* act_between_launches;
};
constexpr int kSlotAct = 2 * (kSlot / 16) * kNsF * 32;

constexpr int kMT = kSlot / 16;

// places past the slot's tokens repeat its last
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
            const int i = a.token_index[slot * kSlot + min(16 * m + (lane >> 2) + 8 * h, nt - 1)];
            const int w = i >> 4, t = i & 15;
            g.f[m][h] = a.windows + ((int64_t)w * 2 + (t >> 3)) * kNsH * 32 + 4 * (t & 7) + (lane & 3);
        }
    return g;
}

struct Shared {
    const uint2* f;
    __device__ void load(int m, int s, uint2& p0, uint2& p1) const {
        p0 = f[(2 * m * kNsF + s) * 32];
        p1 = f[((2 * m + 1) * kNsF + s) * 32];
    }
};

template <class F, int MT, bool AT>
__device__ __forceinline__ void gate_up(const Args& a, int slot, int T, int c, int64_t mat, float (*gu)[kGuRows]) {
    constexpr int NT = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, q = lane & 3;
    const Gather g = gather(a, slot, T, lane);
    for (int pass = 0; pass < 2; ++pass) {
        const int t0 = warp * 4 + pass * NT;
        const int64_t tile0 =
            (AT ? 0 : mat) * (2 * kExpertFF / 8) + (t0 < 16 ? c * 16 + t0 : kExpertFF / 8 + c * 16 + t0 - 16);
        float acc[MT][NT][4] = {};
        hgemm::tile_sums_h<F, NT, MT>(AT ? a.gate_up_at[mat] : a.gate_up, tile0, kHidden / 256, g, lane, acc);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    gu[16 * m + (u < 2 ? n : n + 8)][(t0 + j) * 8 + 2 * q + (u & 1)] = acc[m][j][u];
    }
}

template <class F, int MT, bool AT>
__device__ __forceinline__ void down(const Args& a, int slot, int T, int c, int64_t mat, const uint2* act) {
    constexpr int NT = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = lane >> 2, q = lane & 3;
    const Shared sh{act + lane};
    for (int pass = 0; pass < 4; ++pass) {
        const int t0 = warp * 8 + pass * NT;
        const int64_t tile0 = (AT ? 0 : mat) * (kHidden / 8) + c * (kDnRows / 8) + t0;
        float acc[MT][NT][4] = {};
        hgemm::tile_sums_h<F, NT, MT>(AT ? a.down_at[mat] : a.down, tile0, kExpertFF / 256, sh, lane, acc);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = 16 * m + (u < 2 ? n : n + 8);
                    const int row = c * kDnRows + (t0 + j) * 8 + 2 * q + (u & 1);
                    if (t < T) a.out[(int64_t)a.output_row[slot * kSlot + t] * kHidden + row] = acc[m][j][u];
                }
    }
}

__device__ __forceinline__ void swiglu_quarter(const float (*gu)[kGuRows], int T, int mt, uint2* act, int steps,
                                               int step0) {
    for (int i = threadIdx.x; i < 16 * mt * (kGuRows / 2) / 4; i += blockDim.x) {
        const int t = i / (kGuRows / 8), pos = 4 * (i % (kGuRows / 8));
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float g = gu[t][pos + k], up = gu[t][kGuRows / 2 + pos + k];
            v[k] = t < T ? g / (1.0f + expf(-g)) * up : 0.0f;
        }
        act[((t >> 3) * steps + step0 + pos / 16) * 32 + 4 * (t & 7) + (pos % 16) / 4] =
            make_uint2(hgemm::h2(v[0], v[1]), hgemm::h2(v[2], v[3]));
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
template <class F, bool AT>
__global__ void __cluster_dims__(kC, 1, 1) __launch_bounds__(32 * kWarps, 2) k_expert(Args a) {
    __shared__ __align__(16) float buf[kSlot * kGuRows];
    __shared__ __align__(16) uint2 mine[2 * kMT * kNsC * 32];
    static_assert(sizeof(buf) >= 2 * kMT * kNsF * 32 * sizeof(uint2), "the down activations fit");
    float (*gu)[kGuRows] = reinterpret_cast<float (*)[kGuRows]>(buf);
    uint2* act = reinterpret_cast<uint2*>(buf);
    cg::cluster_group cl = cg::this_cluster();
    const int c = (int)cl.block_rank(), slot = blockIdx.x / kC;
    if (slot >= *a.slot_count) return;  // the whole cluster leaves together
    const int64_t mat = a.slot_expert[slot];
    const int T = a.slot_tokens[slot], mt = (T + 15) / 16;
    if (mt == 1)
        gate_up<F, 1, AT>(a, slot, T, c, mat, gu);
    else
        gate_up<F, kMT, AT>(a, slot, T, c, mat, gu);
    __syncthreads();
    swiglu_quarter(gu, T, mt, mine, kNsC, 0);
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
        down<F, 1, AT>(a, slot, T, c, mat, act);
    else
        down<F, kMT, AT>(a, slot, T, c, mat, act);
}

#else
template <class F, bool AT>
__global__ void k_expert(Args) {}
#endif

// GPUs before sm_90 have no thread-block clusters: the quarters pass through global memory between two launches
template <class F, bool AT>
__global__ void __launch_bounds__(32 * kWarps, 2) k_expert_gate_up(Args a) {
    __shared__ float gu[kSlot][kGuRows];
    const int c = blockIdx.x % kC, slot = blockIdx.x / kC;
    if (slot >= *a.slot_count) return;
    const int T = a.slot_tokens[slot], mt = (T + 15) / 16;
    const int64_t mat = a.slot_expert[slot];
    if (mt == 1)
        gate_up<F, 1, AT>(a, slot, T, c, mat, gu);
    else
        gate_up<F, kMT, AT>(a, slot, T, c, mat, gu);
    __syncthreads();
    swiglu_quarter(gu, T, mt, a.act_between_launches + (int64_t)slot * kSlotAct, kNsF, c * kNsC);
}

template <class F, bool AT>
__global__ void __launch_bounds__(32 * kWarps, 2) k_expert_down(Args a) {
    __shared__ __align__(16) uint2 act[kSlotAct];
    const int c = blockIdx.x % kC, slot = blockIdx.x / kC;
    if (slot >= *a.slot_count) return;
    const int T = a.slot_tokens[slot], mt = (T + 15) / 16;
    const int64_t mat = a.slot_expert[slot];
    const uint2* src = a.act_between_launches + (int64_t)slot * kSlotAct;
    for (int i = threadIdx.x; i < 2 * mt * kNsF * 32; i += blockDim.x) act[i] = src[i];
    __syncthreads();
    if (mt == 1)
        down<F, 1, AT>(a, slot, T, c, mat, act);
    else
        down<F, kMT, AT>(a, slot, T, c, mat, act);
}

template <class F, bool AT>
void launch(const Args& a, int max_slots, cudaStream_t st) {
    if (a.act_between_launches == nullptr) {
        k_expert<F, AT><<<max_slots * kC, 32 * kWarps, 0, st>>>(a);
        return;
    }
    k_expert_gate_up<F, AT><<<max_slots * kC, 32 * kWarps, 0, st>>>(a);
    k_expert_down<F, AT><<<max_slots * kC, 32 * kWarps, 0, st>>>(a);
}

}  // namespace

uint64_t experts_act_bytes() {
    return kSlotAct * sizeof(uint2);
}

void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, uint2* act, cudaStream_t st) {
    const Args a{w.gate_up, w.down, xh, mat, count, ntok, tok, pair, out, w.gu_at, w.dn_at, act};
    const bool at = w.gu_at != nullptr;
    if (w.nl)
        at ? launch<hgemm::HIq4Nl, true>(a, max_slots, st) : launch<hgemm::HIq4Nl, false>(a, max_slots, st);
    else
        at ? launch<hgemm::HIq4, true>(a, max_slots, st) : launch<hgemm::HIq4, false>(a, max_slots, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("experts_chunk: ") + cudaGetErrorString(e));
}

}  // namespace q4
