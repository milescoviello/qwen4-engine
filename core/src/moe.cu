#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "mmg.cuh"
#include "mmq.cuh"
#include "moe.cuh"
#include "mq5.cuh"
#include "mq6.cuh"

namespace q4 {
namespace {

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("moe ") + w + ": " + cudaGetErrorString(e));
}

constexpr int kRouterChunks = 4, kChunk = kHidden / kRouterChunks;

// the warp's sums of its row piece w against the 16 tokens of xs, each formed as the butterfly (xor 16, 8, 4, 2, 1) of
// the lanes' sums forms it, the tokens split between the partners at each level so a level trades only the half kept by
// the other side: 16 shuffles, not 80. Lane l ends with token l / 2's sum.
__device__ __forceinline__ float row_sums16(const float4 (&w)[4], const float4 (*xs)[kChunk / 4], int lane) {
    float a[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        a[t] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = xs[t][lane + 32 * i];
            a[t] += w[i].x * v.x + w[i].y * v.y + w[i].z * v.z + w[i].w * v.w;
        }
    }
#pragma unroll
    for (int o = 16, n = 8; o > 1; o >>= 1, n >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float send = up ? a[i] : a[n + i], keep = up ? a[n + i] : a[i];
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return a[0] + __shfl_xor_sync(0xffffffffu, a[0], 1);
}

// partial[c][t][row] = W[row][chunk c] . x[t][chunk c]; one warp per row, the chunk of every token in shared memory
__global__ void __launch_bounds__(256)
    k_router(const float* __restrict__ W, const float* __restrict__ x, int T, float* __restrict__ partial) {
    __shared__ float4 xs[16][kChunk / 4];
    const int c = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < 16 * kChunk / 4; i += blockDim.x)
        xs[i / (kChunk / 4)][i % (kChunk / 4)] =
            i / (kChunk / 4) < T ? reinterpret_cast<const float4*>(x + (int64_t)(i / (kChunk / 4)) * kHidden +
                                                                   c * kChunk)[i % (kChunk / 4)]
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();
    if (row >= kMats) return;
    float4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = __ldg(reinterpret_cast<const float4*>(W + (int64_t)row * kHidden + c * kChunk) + lane + 32 * i);
    const float a = row_sums16(w, xs, lane);
    if ((lane & 1) == 0 && lane / 2 < T) partial[((int64_t)c * 16 + lane / 2) * kMats + row] = a;
}

// k_router over a prompt chunk of n tokens: partial[c][t][row], blockIdx.z taking 64 of them with each warp's piece
// of its row read once for them, every token's sum as k_router forms it
__global__ void __launch_bounds__(256)
    k_router_chunk(const float* __restrict__ W, const float* __restrict__ x, int n, float* __restrict__ partial) {
    __shared__ float4 xs[16][kChunk / 4];
    const int c = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    float4 w[4] = {};
    if (row < kMats)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[i] = __ldg(reinterpret_cast<const float4*>(W + (int64_t)row * kHidden + c * kChunk) + lane + 32 * i);
    for (int t0 = blockIdx.z * 64; t0 < min(n, (int)(blockIdx.z + 1) * 64); t0 += 16) {
        const int T = min(16, n - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * kChunk / 4; i += blockDim.x)
            xs[i / (kChunk / 4)][i % (kChunk / 4)] =
                i / (kChunk / 4) < T ? reinterpret_cast<const float4*>(x + (int64_t)(t0 + i / (kChunk / 4)) * kHidden +
                                                                       c * kChunk)[i % (kChunk / 4)]
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();
        if (row >= kMats) continue;
        const float a = row_sums16(w, xs, lane);
        if ((lane & 1) == 0 && lane / 2 < T) partial[((int64_t)c * kMaxChunk + t0 + lane / 2) * kMats + row] = a;
    }
}

// token t's routing by one warp, from router partials in kRouterChunks blocks of rs rows (kMats wide): softmax over
// 256, the 8 largest (lower id on ties) renormalized, the shared gate's sigmoid
__device__ __forceinline__ void route_token(const float* __restrict__ partial, int rs, int t, int lane,
                                            int (&id)[kTopK], float (&wt)[kTopK], float& shw) {
    auto logit = [&](int e) {
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < kRouterChunks; ++c) v += partial[((int64_t)c * rs + t) * kMats + e];
        return v;
    };
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, p[i] = logit(lane + 32 * i));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float z = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) z += (p[i] = expf(p[i] - m));
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    float sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        float bv = -1.0f;
        int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (p[i] > bv) {
                bv = p[i];
                bi = lane + 32 * i;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        wt[k] = bv / z;
        id[k] = bi;
        sum += wt[k];
        if ((bi & 31) == lane) p[bi >> 5] = -1.0f;
    }
#pragma unroll
    for (int k = 0; k < kTopK; ++k) wt[k] /= sum;
    shw = 1.0f / (1.0f + expf(-logit(kExperts)));
}

// warp t: route_token; then the union of the window's experts in id order with the shared expert last, each
// (token, k)'s slot in it, and each slot's tokens in order (the shared expert's: all of them)
__global__ void k_route(const float* __restrict__ partial, int T, int* topk, float* topw, float* shw, int* ids,
                        int* count, int* slot_of, int* ntok, int* tok, uint32_t* hits) {
    __shared__ int used[kExperts], pos[kExperts], tk[16 * kTopK], wsum[kExperts / 32];
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < kExperts) used[threadIdx.x] = 0;
    __syncthreads();
    if (t < T) {
        int id[kTopK];
        float wt[kTopK], sg;
        route_token(partial, 16, t, lane, id, wt, sg);
        if (lane < kTopK) {
            topk[t * kTopK + lane] = tk[t * kTopK + lane] = id[lane];
            topw[t * kTopK + lane] = wt[lane];
            used[id[lane]] = 1;
            if (hits != nullptr) atomicAdd(hits + id[lane], 1u);
        }
        if (lane == 0) shw[t] = sg;
    }
    __syncthreads();
    const int e = threadIdx.x;
    unsigned ballot = 0;
    if (e < kExperts) {
        ballot = __ballot_sync(0xffffffffu, used[e]);
        if (lane == 0) wsum[t] = __popc(ballot);
    }
    __syncthreads();
    if (e < kExperts) {
        int base = 0;
        for (int w = 0; w < t; ++w) base += wsum[w];
        const int p = base + __popc(ballot & ((1u << lane) - 1u));
        pos[e] = p;
        if (used[e]) ids[p] = e;
        if (e == kExperts - 1) {
            const int n = p + used[e];
            ids[n] = kExperts;
            count[0] = n + 1, count[1] = n;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * kTopK; i += blockDim.x) slot_of[i] = pos[tk[i]];
    if (e < kExperts && used[e]) {
        int m = 0;
        for (int u = 0; u < T; ++u)
            for (int k = 0; k < kTopK; ++k)
                if (tk[u * kTopK + k] == e) tok[pos[e] * 16 + m++] = u;
        ntok[pos[e]] = m;
    }
    if (e == kExperts) {
        const int sh = pos[kExperts - 1] + used[kExperts - 1];
        for (int u = 0; u < T; ++u) tok[sh * 16 + u] = u;
        ntok[sh] = T;
    }
}

// a warp per token of a prompt chunk: its experts, their weights and the shared gate (route_token)
__global__ void k_route_chunk(const float* __restrict__ partial, int n, int* topk, float* topw, float* shw,
                              uint32_t* hits) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= n) return;
    int id[kTopK];
    float wt[kTopK], sg;
    route_token(partial, kMaxChunk, t, lane, id, wt, sg);
    if (lane < kTopK) {
        topk[t * kTopK + lane] = id[lane];
        topw[t * kTopK + lane] = wt[lane];
        if (hits != nullptr) atomicAdd(hits + id[lane], 1u);
    }
    if (lane == 0) shw[t] = sg;
}

// y[t][i] = sum_k w[t][k] down[slot_of[t][k]][t][i] + shw[t] down[shared][t][i], k in top-k order
__global__ void k_combine(const float* __restrict__ down, const float* __restrict__ topw,
                          const int* __restrict__ slot_of, const float* __restrict__ shw, const int* __restrict__ count,
                          float* __restrict__ y) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
        a += topw[t * kTopK + k] * down[((int64_t)slot_of[t * kTopK + k] * 16 + t) * kHidden + i];
    y[(int64_t)t * kHidden + i] = a + shw[t] * down[((int64_t)(*count - 1) * 16 + t) * kHidden + i];
}

// the chunk's (token, expert) pairs into slots of up to kSlot tokens per expert, the shared expert's slots for every
// token last; a pair's place within its expert's slots follows the order of arrival (every token's sums are its own)
__global__ void k_group(const int* __restrict__ topk, int n, int* mat, int* ntok, int* tok, int* pair, int* count) {
    __shared__ int cnt[kMats], base[kMats + 1], fill[kMats];
    for (int e = threadIdx.x; e < kMats; e += blockDim.x) cnt[e] = fill[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n * kTopK; i += blockDim.x) atomicAdd(&cnt[topk[i]], 1);
    if (threadIdx.x == 0) cnt[kExperts] = n;
    __syncthreads();
    if (threadIdx.x == 0) {
        base[0] = 0;
        for (int e = 0; e < kMats; ++e) base[e + 1] = base[e] + (cnt[e] + kSlot - 1) / kSlot;
        count[0] = base[kMats], count[1] = base[kExperts];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kMats; e += blockDim.x)
        for (int j = 0; j < (cnt[e] + kSlot - 1) / kSlot; ++j) {
            mat[base[e] + j] = e;
            ntok[base[e] + j] = min(kSlot, cnt[e] - kSlot * j);
        }
    for (int i = threadIdx.x; i < n * (kTopK + 1); i += blockDim.x) {
        const int g = i / (kTopK + 1), k = i % (kTopK + 1);
        const int e = k < kTopK ? topk[g * kTopK + k] : kExperts;
        const int p = k < kTopK ? atomicAdd(&fill[e], 1) : g;
        const int slot = base[e] + p / kSlot;
        tok[slot * kSlot + p % kSlot] = g;
        pair[slot * kSlot + p % kSlot] = i;
    }
}

// y[g][i] = sum_k w[g][k] out[g][k][i] + shw[g] out[g][8][i], k in top-k order
__global__ void k_combine_chunk(const float* __restrict__ out, const float* __restrict__ topw,
                                const float* __restrict__ shw, float* __restrict__ y) {
    const int g = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const float* o = out + (int64_t)g * (kTopK + 1) * kHidden + i;
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) a += topw[g * kTopK + k] * o[(int64_t)k * kHidden];
    y[(int64_t)g * kHidden + i] = a + shw[g] * o[(int64_t)kTopK * kHidden];
}

template <class P>
P* alloc(size_t n) {
    P* p;
    if (cudaMalloc(&p, n * sizeof(P)) != cudaSuccess) throw std::runtime_error("moe: out of VRAM");
    cudaMemset(p, 0, n * sizeof(P));
    return p;
}

}  // namespace

namespace {

using RoutedMmv = void (*)(const uint8_t*, int64_t, int, const QAct&, float*, const MmvBatch&, int, const int*,
                           const int*, cudaStream_t);
RoutedMmv routed_mmv(XFmt f) {
    switch (f) {
        case XFmt::Iq4Xs:
            return mmv_iq4xs_routed;
        case XFmt::Iq4Nl:
            return mmv_iq4nl_routed;
        case XFmt::Q8:
            return mmv_q8_routed;
        case XFmt::Q5K:
            return mmv_q5k_routed;
        case XFmt::Q6K:
            return mmv_q6k_routed;
    }
    throw std::runtime_error("moe: unknown expert format");
}

uint64_t (*tiled_bytes(XFmt f))(int64_t, int) {
    switch (f) {
        case XFmt::Iq4Xs:
            return tiled_iq4xs_bytes;
        case XFmt::Iq4Nl:
            return tiled_iq4nl_bytes;
        case XFmt::Q8:
            return tiled_q8_bytes;
        case XFmt::Q5K:
            return tiled_q5k_bytes;
        case XFmt::Q6K:
            return tiled_q6k_bytes;
    }
    throw std::runtime_error("moe: unknown expert format");
}
void (*tiler(XFmt f))(const uint8_t*, int64_t, int, uint8_t*, cudaStream_t) {
    switch (f) {
        case XFmt::Iq4Xs:
            return tile_iq4xs;
        case XFmt::Iq4Nl:
            return tile_iq4nl;
        case XFmt::Q8:
            return tile_q8;
        case XFmt::Q5K:
            return tile_q5k;
        case XFmt::Q6K:
            return tile_q6k;
    }
    throw std::runtime_error("moe: unknown expert format");
}

// n experts' gate, up (format gu) and down (dn) (raw GGUF blocks, expert e at e times a matrix) tiled into [gate | up]
// and down
void tile_experts(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, XFmt gu, XFmt dnf,
                  uint8_t*& gate_up, uint8_t*& dn, cudaStream_t st) {
    const uint64_t sb = xfmt_block_bytes(gu);
    const uint64_t mat_h = (uint64_t)kExpertFF * (kHidden / 256 * sb);
    uint8_t* gu_raw = alloc<uint8_t>(n * 2 * mat_h);
    for (int e = 0; e < n; ++e) {
        cudaMemcpyAsync(gu_raw + 2 * e * mat_h, gate + e * mat_h, mat_h, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(gu_raw + (2 * e + 1) * mat_h, up + e * mat_h, mat_h, cudaMemcpyDeviceToDevice, st);
    }
    gate_up = alloc<uint8_t>(tiled_bytes(gu)((int64_t)n * 2 * kExpertFF, kHidden));
    dn = alloc<uint8_t>(tiled_bytes(dnf)((int64_t)n * kHidden, kExpertFF));
    tiler(gu)(gu_raw, (int64_t)n * 2 * kExpertFF, kHidden, gate_up, st);
    tiler(dnf)(down, (int64_t)n * kHidden, kExpertFF, dn, st);
    cudaStreamSynchronize(st);
    cudaFree(gu_raw);
}

}  // namespace

XFmt xfmt_of(int t) {
    switch (t) {
        case 23:
            return XFmt::Iq4Xs;
        case 20:
            return XFmt::Iq4Nl;
        case 8:
            return XFmt::Q8;
        case 13:
            return XFmt::Q5K;
        case 14:
            return XFmt::Q6K;
    }
    throw std::runtime_error("moe: expert weights of GGUF type " + std::to_string(t) +
                             " (IQ4_XS, IQ4_NL, Q8_0, Q5_K or Q6_K)");
}
uint64_t xfmt_block_bytes(XFmt f) {
    switch (f) {
        case XFmt::Iq4Xs:
            return 136;
        case XFmt::Iq4Nl:
            return 144;
        case XFmt::Q8:
            return 272;
        case XFmt::Q5K:
            return 176;
        case XFmt::Q6K:
            return 210;
    }
    throw std::runtime_error("moe: unknown expert format");
}

uint64_t expert_bytes(XFmt gu, XFmt dn) {
    return tiled_bytes(gu)(2 * kExpertFF, kHidden) + tiled_bytes(dn)(kHidden, kExpertFF);
}

namespace {

// the routed experts tiled straight to their places: the ones flagged cold to pinned host memory, the others to a
// compact device buffer; per expert its tiles' address in gu_tab and dn_tab
void tile_placed(const MoeRaw& r, MoeWeights& w, cudaStream_t st) {
    if (w.gu == XFmt::Iq4Xs || w.gu == XFmt::Iq4Nl || w.dn == XFmt::Iq4Xs || w.dn == XFmt::Iq4Nl)
        throw std::runtime_error("moe: experts in host RAM need tiles that hold their scales (Q8_0, Q5_K, Q6_K)");
    const uint64_t gb = tiled_bytes(w.gu)(2 * kExpertFF, kHidden), db = tiled_bytes(w.dn)(kHidden, kExpertFF);
    const uint64_t mat_h = (uint64_t)kExpertFF * (kHidden / 256 * xfmt_block_bytes(w.gu));  // a raw gate or up
    const uint64_t mat_d = (uint64_t)kHidden * (kExpertFF / 256 * xfmt_block_bytes(w.dn));  // a raw down
    int nc = 0;
    for (int e = 0; e < kExperts; ++e) nc += r.cold[e] != 0;
    uint8_t* dev = alloc<uint8_t>((kExperts - nc) * (gb + db));
    if (cudaHostAlloc(&w.host, nc * (gb + db), cudaHostAllocMapped) != cudaSuccess)
        throw std::runtime_error("moe: no pinned host memory for the cold experts");
    uint8_t* host_dev = nullptr;
    if (cudaHostGetDevicePointer(&host_dev, w.host, 0) != cudaSuccess)
        throw std::runtime_error("moe: the cold experts' host memory is not mapped");
    uint8_t* gu_raw = alloc<uint8_t>(2 * mat_h);  // one expert's gate | up
    std::vector<const uint8_t*> tab(2 * kExperts);
    int hot_i = 0, cold_i = 0;
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* g = r.cold[e] ? host_dev + cold_i++ * (gb + db) : dev + hot_i++ * (gb + db);
        cudaMemcpyAsync(gu_raw, r.gate + e * mat_h, mat_h, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(gu_raw + mat_h, r.up + e * mat_h, mat_h, cudaMemcpyDeviceToDevice, st);
        tiler(w.gu)(gu_raw, 2 * kExpertFF, kHidden, g, st);
        tiler(w.dn)(r.down + e * mat_d, kHidden, kExpertFF, g + gb, st);
        tab[e] = g, tab[kExperts + e] = g + gb;
    }
    const uint8_t** t = alloc<const uint8_t*>(2 * kExperts);
    cudaMemcpyAsync(t, tab.data(), tab.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    cudaFree(gu_raw);
    w.gate_up = dev, w.down = nullptr;  // the hot experts' buffer (freed by moe_release)
    w.gu_tab = t, w.dn_tab = t + kExperts;
}

}  // namespace

MoeWeights moe_prepare(const MoeRaw& r, cudaStream_t st) {
    MoeWeights w;
    w.gu = r.gu, w.dn = r.dn, w.sh = r.sh;
    if (r.cold != nullptr)
        tile_placed(r, w, st);
    else
        tile_experts(r.gate, r.up, r.down, kExperts, r.gu, r.dn, w.gate_up, w.down, st);
    tile_experts(r.sh_gate, r.sh_up, r.sh_down, 1, r.sh, r.sh, w.sh_gate_up, w.sh_down, st);
    w.router = alloc<float>((size_t)kMats * kHidden);
    cudaMemcpyAsync(w.router, r.router, (size_t)kExperts * kHidden * 4, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(w.router + (size_t)kExperts * kHidden, r.sh_router, kHidden * 4, cudaMemcpyDeviceToDevice, st);
    cudaStreamSynchronize(st);
    check("prepare");
    return w;
}

void moe_release(MoeWeights& w) {
    if (w.gu_tab != nullptr) cudaFree(const_cast<const uint8_t**>(w.gu_tab));
    if (w.host != nullptr) cudaFreeHost(w.host);
    cudaFree(w.router);
    cudaFree(w.gate_up);
    cudaFree(w.down);
    cudaFree(w.sh_gate_up);
    cudaFree(w.sh_down);
    w = MoeWeights{};
}

MoeScratch moe_alloc() {
    MoeScratch s{};
    s.side = side_create();
    s.logits = alloc<float>(4 * 16 * kMats);
    s.topk = alloc<int>(16 * kTopK);
    s.topw = alloc<float>(16 * kTopK);
    s.slot_of = alloc<int>(16 * kTopK);
    s.shw = alloc<float>(16);
    s.ids = alloc<int>(kMaxSlots);
    s.count = alloc<int>(2);
    s.ntok = alloc<int>(kMaxSlots);
    s.tok = alloc<int>(kMaxSlots * 16);
    s.gu = alloc<float>((size_t)kMaxSlots * 16 * 2 * kExpertFF);
    s.down = alloc<float>((size_t)kMaxSlots * 16 * kHidden);
    s.x.frag = alloc<uint4>(qact_frag_bytes(kHidden) / 16);
    s.x.scale = alloc<float4>(qact_scale_bytes(kHidden) / 16);
    s.h.frag = alloc<uint4>(kMaxSlots * qact_frag_bytes(kExpertFF) / 16);
    s.h.scale = alloc<float4>(kMaxSlots * qact_scale_bytes(kExpertFF) / 16);
    return s;
}

void moe_free(MoeScratch& s) {
    for (void* p : {(void*)s.logits, (void*)s.topk, (void*)s.topw, (void*)s.slot_of, (void*)s.shw, (void*)s.ids,
                    (void*)s.count, (void*)s.ntok, (void*)s.tok, (void*)s.gu, (void*)s.down, (void*)s.x.frag,
                    (void*)s.x.scale, (void*)s.h.frag, (void*)s.h.scale})
        cudaFree(p);
    side_free(s.side);
    s = MoeScratch{};
}

void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st) {
    if (T < 1 || T > 16) throw std::runtime_error("moe_forward: 1 to 16 tokens");
    const int slots = T * kTopK + 1;
    k_router<<<dim3((kMats + 7) / 8, kRouterChunks), 256, 0, st>>>(w.router, x, T, s.logits);
    k_route<<<1, 512, 0, st>>>(s.logits, T, s.topk, s.topw, s.shw, s.ids, s.count, s.slot_of, s.ntok, s.tok, w.hits);
    check("route");
    quantize_act(x, T, kHidden, s.x, st);
    MmvBatch b{};
    b.ids = s.ids;
    b.count = s.count;
    b.y_stride = 16 * 2 * kExpertFF;
    const auto mm = routed_mmv(w.gu), mm_dn = routed_mmv(w.dn), mm_sh = routed_mmv(w.sh);
    // the routed slots, then the shared expert's (the last) from its own weights
    MmvBatch br = b, bs = b;
    br.count = s.count + 1;
    br.tab = w.gu_tab;
    bs.first = s.count + 1, bs.id_base = kExperts;
    // the shared expert's matmuls (its own format) beside the routed experts'
    cudaEventRecord(s.side.fork, st);
    cudaStreamWaitEvent(s.side.s, s.side.fork);
    mm_sh(w.sh_gate_up, 2 * kExpertFF, kHidden, s.x, s.gu, bs, slots, s.ntok, s.tok, s.side.s);
    cudaEventRecord(s.side.join, s.side.s);
    mm(w.gate_up, 2 * kExpertFF, kHidden, s.x, s.gu, br, slots, s.ntok, s.tok, st);
    cudaStreamWaitEvent(st, s.side.join);
    quantize_act_batch(s.gu, T, kExpertFF, s.h, s.count, slots, 16 * 2 * kExpertFF, true, st);
    MmvBatch bd = b;
    bd.frag_stride = qact_frag_bytes(kExpertFF) / 16;
    bd.scale_stride = qact_scale_bytes(kExpertFF) / 16;
    bd.y_stride = 16 * kHidden;
    MmvBatch bdr = bd, bds = bd;
    bdr.count = s.count + 1;
    bdr.tab = w.dn_tab;
    bds.first = s.count + 1, bds.id_base = kExperts;
    cudaEventRecord(s.side.fork, st);
    cudaStreamWaitEvent(s.side.s, s.side.fork);
    mm_sh(w.sh_down, kHidden, kExpertFF, s.h, s.down, bds, slots, s.ntok, s.tok, s.side.s);
    cudaEventRecord(s.side.join, s.side.s);
    mm_dn(w.down, kHidden, kExpertFF, s.h, s.down, bdr, slots, s.ntok, s.tok, st);
    cudaStreamWaitEvent(st, s.side.join);
    if (y != nullptr) moe_combine(s, T, y, st);
}

Side side_create() {
    Side d;
    if (cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&d.fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&d.join, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("moe: no side stream");
    return d;
}
void side_free(Side& d) {
    if (d.s != nullptr) cudaStreamDestroy(d.s);
    if (d.fork != nullptr) cudaEventDestroy(d.fork);
    if (d.join != nullptr) cudaEventDestroy(d.join);
    d = Side{};
}

MoeChunk moe_chunk_alloc() {
    MoeChunk s{};
    s.xh = alloc<uint2>((size_t)kMaxChunk / 16 * 2 * (kHidden / 16) * 32);
    s.logits = alloc<float>((size_t)kRouterChunks * kMaxChunk * kMats);
    s.topk = alloc<int>(kMaxChunk * kTopK);
    s.topw = alloc<float>(kMaxChunk * kTopK);
    s.shw = alloc<float>(kMaxChunk);
    s.mat = alloc<int>(kMaxChunkSlots);
    s.ntok = alloc<int>(kMaxChunkSlots);
    s.tok = alloc<int>(kMaxChunkSlots * kSlot);
    s.pair = alloc<int>(kMaxChunkSlots * kSlot);
    s.count = alloc<int>(2);
    s.out = alloc<float>((size_t)kMaxChunk * (kTopK + 1) * kHidden);
    if (std::getenv("Q4_CHUNK_INT8") != nullptr) {
        s.q.frag = alloc<uint4>((size_t)(kMaxChunk / 16) * qact_frag_bytes(kHidden) / 16);
        s.q.scale = alloc<float4>((size_t)(kMaxChunk / 16) * qact_scale_bytes(kHidden) / 16);
    }
    return s;
}

void moe_chunk_free(MoeChunk& s) {
    for (void* p :
         {(void*)s.xh, (void*)s.logits, (void*)s.topk, (void*)s.pair, (void*)s.topw, (void*)s.shw, (void*)s.mat,
          (void*)s.ntok, (void*)s.tok, (void*)s.count, (void*)s.out, (void*)s.q.frag, (void*)s.q.scale})
        cudaFree(p);
    s = MoeChunk{};
}

void moe_forward_chunk(const MoeWeights& w, const float* x, int n, MoeChunk& s, float* y, cudaStream_t st) {
    if (n < 1 || n > kMaxChunk) throw std::runtime_error("moe_forward_chunk: 1 to kMaxChunk tokens");
    k_router_chunk<<<dim3((kMats + 7) / 8, kRouterChunks, (n + 63) / 64), 256, 0, st>>>(w.router, x, n, s.logits);
    k_route_chunk<<<(n + 7) / 8, 256, 0, st>>>(s.logits, n, s.topk, s.topw, s.shw, w.hits);
    check("chunk route");
    prep_h(x, n, kHidden, s.xh, st);
    k_group<<<1, 1024, 0, st>>>(s.topk, n, s.mat, s.ntok, s.tok, s.pair, s.count);
    if (s.q.frag != nullptr) quantize_chunk(x, n, kHidden, s.q, st);
    experts_chunk(w, s.xh, s.mat, s.count, s.ntok, s.tok, s.pair, kMaxChunkSlots, s.out, s.q.frag ? &s.q : nullptr, st);
    k_combine_chunk<<<dim3(kHidden / 256, n), 256, 0, st>>>(s.out, s.topw, s.shw, y);
    check("chunk combine");
}

void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st) {
    k_combine<<<dim3(kHidden / 256, T), 256, 0, st>>>(s.down, s.topw, s.slot_of, s.shw, s.count, y);
    check("combine");
}

}  // namespace q4
