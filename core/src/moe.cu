#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpuexp.hpp"
#include "mmg.cuh"
#include "moe.cuh"

namespace q4 {
namespace {

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("moe ") + w + ": " + cudaGetErrorString(e));
}

constexpr int kRouterChunks = 4, kChunk = kHidden / kRouterChunks;

// partial[c][t][row] = W[row][chunk c] . x[t][chunk c]; one warp per row, the chunk of every token in shared memory
__global__ void __launch_bounds__(256)
    k_router(const float* __restrict__ W, const float* __restrict__ x, int T, float* __restrict__ partial) {
    __shared__ float4 xs[16][kChunk / 4];
    const int c = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < T * kChunk / 4; i += blockDim.x)
        xs[i / (kChunk / 4)][i % (kChunk / 4)] =
            reinterpret_cast<const float4*>(x + (int64_t)(i / (kChunk / 4)) * kHidden + c * kChunk)[i % (kChunk / 4)];
    __syncthreads();
    if (row >= kMats) return;
    float4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = __ldg(reinterpret_cast<const float4*>(W + (int64_t)row * kHidden + c * kChunk) + lane + 32 * i);
    for (int t = 0; t < T; ++t) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = xs[t][lane + 32 * i];
            a += w[i].x * v.x + w[i].y * v.y + w[i].z * v.z + w[i].w * v.w;
        }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) partial[((int64_t)c * 16 + t) * kMats + row] = a;
    }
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
        for (int i = threadIdx.x; i < T * kChunk / 4; i += blockDim.x)
            xs[i / (kChunk / 4)][i % (kChunk / 4)] = reinterpret_cast<const float4*>(
                x + (int64_t)(t0 + i / (kChunk / 4)) * kHidden + c * kChunk)[i % (kChunk / 4)];
        __syncthreads();
        if (row >= kMats) continue;
        for (int t = 0; t < T; ++t) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = xs[t][lane + 32 * i];
                a += w[i].x * v.x + w[i].y * v.y + w[i].z * v.z + w[i].w * v.w;
            }
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) partial[((int64_t)c * kMaxChunk + t0 + t) * kMats + row] = a;
        }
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

// warp t: route_token; then the union of the window's experts in id order with the shared expert last, and each
// (token, k)'s slot in it
__global__ void k_route(const float* __restrict__ partial, int T, int* topk, float* topw, float* shw, int* ids,
                        int* count, int* slot_of) {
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
            *count = n + 1;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * kTopK; i += blockDim.x) slot_of[i] = pos[tk[i]];
}

// a warp per token of a prompt chunk: its experts, their weights and the shared gate (route_token)
__global__ void k_route_chunk(const float* __restrict__ partial, int n, int* topk, float* topw, float* shw) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= n) return;
    int id[kTopK];
    float wt[kTopK], sg;
    route_token(partial, kMaxChunk, t, lane, id, wt, sg);
    if (lane < kTopK) {
        topk[t * kTopK + lane] = id[lane];
        topw[t * kTopK + lane] = wt[lane];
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

// the chunk's (token, expert) pairs into slots of up to 16 tokens per expert, the shared expert's slots for every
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
        for (int e = 0; e < kMats; ++e) base[e + 1] = base[e] + (cnt[e] + 15) / 16;
        *count = base[kMats];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kMats; e += blockDim.x)
        for (int j = 0; j < (cnt[e] + 15) / 16; ++j) {
            mat[base[e] + j] = e;
            ntok[base[e] + j] = min(16, cnt[e] - 16 * j);
        }
    for (int i = threadIdx.x; i < n * (kTopK + 1); i += blockDim.x) {
        const int g = i / (kTopK + 1), k = i % (kTopK + 1);
        const int e = k < kTopK ? topk[g * kTopK + k] : kExperts;
        const int p = k < kTopK ? atomicAdd(&fill[e], 1) : g;
        const int slot = base[e] + p / 16;
        tok[slot * 16 + p % 16] = g;
        pair[slot * 16 + p % 16] = i;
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

__global__ void k_count(const int* __restrict__ topk, int n, unsigned long long* __restrict__ counts) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * kTopK; i += gridDim.x * blockDim.x)
        atomicAdd(&counts[topk[i]], 1ull);
}

uint64_t gu_bytes(bool nl) {
    return nl ? tiled_iq4nl_bytes(2 * kExpertFF, kHidden) : tiled_iq4xs_bytes(2 * kExpertFF, kHidden);
}
uint64_t dn_bytes(bool nl) {
    return nl ? tiled_iq4nl_bytes(kHidden, kExpertFF) : tiled_iq4xs_bytes(kHidden, kExpertFF);
}

}  // namespace

// the host side of a placement: each matrix's VRAM slot or host block place (-1 where not), the host copies of the
// device tables, and one expert of VRAM scratch for a swap
struct MoeHome {
    std::vector<int> slot, pos;
    std::vector<uint8_t*> loan;  // a host expert's VRAM copy (moe_loan), or null
    std::vector<const uint8_t*> at, sat;
    std::vector<uint8_t> in_host;
    uint8_t *hdev = nullptr, *staging = nullptr, *scratch = nullptr;
    const uint8_t** tab = nullptr;
    const uint8_t** stab = nullptr;
    uint8_t* flags = nullptr;
    ~MoeHome() { cudaFree(scratch); }
};

namespace {

// moves the experts outside in_vram from w's tiled tensors into one pinned, mapped host block (each expert's gate/up
// then its down), the rest into VRAM tensors of only them, and gives every matrix its address (and with staging, its
// address when the host block is copied there)
void place(MoeWeights& w, const bool* in_vram, uint8_t* staging, cudaStream_t st) {
    const uint64_t gb = gu_bytes(w.nl), db = dn_bytes(w.nl);
    int nv = 1;  // the shared expert
    for (int e = 0; e < kExperts; ++e) nv += in_vram[e] ? 1 : 0;
    uint8_t* gu = alloc<uint8_t>(nv * gb);
    uint8_t* dn = alloc<uint8_t>(nv * db);
    uint8_t *host = nullptr, *hdev = nullptr;
    const uint64_t hb = (uint64_t)(kMats - nv) * (gb + db);
    if (cudaHostAlloc(&host, std::max<uint64_t>(hb, 1), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&hdev, host, 0) != cudaSuccess)
        throw std::runtime_error("moe: no pinned host memory for " + std::to_string(hb >> 20) + " MiB of experts");
    auto h = std::make_shared<MoeHome>();
    h->slot.assign(kMats, -1);
    h->pos.assign(kMats, -1);
    h->loan.assign(kMats, nullptr);
    std::vector<const uint8_t*>& at = h->at;
    std::vector<const uint8_t*>& sat = h->sat;
    std::vector<uint8_t>& in_host = h->in_host;
    at.resize(2 * kMats);
    sat.resize(2 * kMats);
    in_host.resize(kMats);
    for (int e = 0, iv = 0, ih = 0; e < kMats; ++e) {
        const bool v = e == kExperts || in_vram[e];
        in_host[e] = v ? 0 : 1;
        (v ? h->slot[e] : h->pos[e]) = v ? iv : ih;
        uint8_t* g = v ? gu + iv * gb : host + ih * (gb + db);
        uint8_t* d = v ? dn + iv * db : g + gb;
        cudaMemcpyAsync(g, w.gate_up + e * gb, gb, cudaMemcpyDefault, st);
        cudaMemcpyAsync(d, w.down + e * db, db, cudaMemcpyDefault, st);
        at[e] = v ? g : hdev + (g - host);
        at[kMats + e] = v ? d : hdev + (d - host);
        sat[e] = v ? g : staging + (g - host);
        sat[kMats + e] = v ? d : staging + (d - host);
        ++(v ? iv : ih);
    }
    const uint8_t** tab = alloc<const uint8_t*>(2 * kMats);
    cudaMemcpyAsync(tab, at.data(), at.size() * sizeof(at[0]), cudaMemcpyHostToDevice, st);
    uint8_t* flags = alloc<uint8_t>(kMats);
    cudaMemcpyAsync(flags, in_host.data(), kMats, cudaMemcpyHostToDevice, st);
    const uint8_t** stab = nullptr;
    if (staging != nullptr) {
        stab = alloc<const uint8_t*>(2 * kMats);
        cudaMemcpyAsync(stab, sat.data(), sat.size() * sizeof(sat[0]), cudaMemcpyHostToDevice, st);
    }
    cudaStreamSynchronize(st);
    check("place");
    cudaFree(w.gate_up);
    cudaFree(w.down);
    w.gate_up = gu;
    w.down = dn;
    w.gu_at = tab;
    w.dn_at = tab + kMats;
    w.in_host = flags;
    w.host_mem = host;
    w.host_bytes = hb;
    if (stab != nullptr) {
        w.gu_stage = stab;
        w.dn_stage = stab + kMats;
    }
    h->hdev = hdev;
    h->staging = staging;
    h->tab = tab;
    h->stab = stab;
    h->flags = flags;
    h->scratch = alloc<uint8_t>(gb + db);
    w.home = h;
}

}  // namespace

uint64_t moe_expert_bytes(bool nl) {
    return gu_bytes(nl) + dn_bytes(nl);
}

void moe_count(const int* topk, int n, unsigned long long* counts, cudaStream_t st) {
    k_count<<<(n * kTopK + 255) / 256, 256, 0, st>>>(topk, n, counts);
    check("count");
}

MoeWeights moe_prepare(const MoeRaw& r, cudaStream_t st, const bool* in_vram, uint8_t* staging) {
    const uint64_t sb = r.nl ? 8 * 18 : 136;  // bytes of 256 values
    const uint64_t rb_h = kHidden / 256 * sb, rb_f = kExpertFF / 256 * sb;
    const uint64_t mat_h = (uint64_t)kExpertFF * rb_h, mat_f = (uint64_t)kHidden * rb_f;
    uint8_t* gu_raw = alloc<uint8_t>(kMats * 2 * mat_h);
    uint8_t* dn_raw = alloc<uint8_t>(kMats * mat_f);
    for (int e = 0; e < kMats; ++e) {
        const uint8_t* g = e < kExperts ? r.gate + e * mat_h : r.sh_gate;
        const uint8_t* u = e < kExperts ? r.up + e * mat_h : r.sh_up;
        const uint8_t* d = e < kExperts ? r.down + e * mat_f : r.sh_down;
        cudaMemcpyAsync(gu_raw + 2 * e * mat_h, g, mat_h, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(gu_raw + (2 * e + 1) * mat_h, u, mat_h, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(dn_raw + e * mat_f, d, mat_f, cudaMemcpyDeviceToDevice, st);
    }
    MoeWeights w;
    w.nl = r.nl;
    const auto bytes = r.nl ? tiled_iq4nl_bytes : tiled_iq4xs_bytes;
    const auto tile = r.nl ? tile_iq4nl : tile_iq4xs;
    w.gate_up = alloc<uint8_t>(bytes((int64_t)kMats * 2 * kExpertFF, kHidden));
    w.down = alloc<uint8_t>(bytes((int64_t)kMats * kHidden, kExpertFF));
    tile(gu_raw, (int64_t)kMats * 2 * kExpertFF, kHidden, w.gate_up, st);
    tile(dn_raw, (int64_t)kMats * kHidden, kExpertFF, w.down, st);
    w.router = alloc<float>((size_t)kMats * kHidden);
    cudaMemcpyAsync(w.router, r.router, (size_t)kExperts * kHidden * 4, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(w.router + (size_t)kExperts * kHidden, r.sh_router, kHidden * 4, cudaMemcpyDeviceToDevice, st);
    cudaStreamSynchronize(st);
    cudaFree(gu_raw);
    cudaFree(dn_raw);
    check("prepare");
    if (in_vram != nullptr && !std::all_of(in_vram, in_vram + kExperts, [](bool v) { return v; }))
        place(w, in_vram, staging, st);
    return w;
}

bool moe_in_vram(const MoeWeights& w, int e) {
    return w.home == nullptr || w.home->slot[e] >= 0;
}

void moe_swap(MoeWeights& w, int a, int b, cudaStream_t st) {
    MoeHome& h = *w.home;
    if (a == kExperts || b == kExperts || h.slot[a] < 0 || h.pos[b] < 0 || h.loan[b] != nullptr)
        throw std::runtime_error("moe_swap: a routed expert in VRAM and one in host memory, not on loan");
    const uint64_t gb = gu_bytes(w.nl), db = dn_bytes(w.nl);
    const int s = h.slot[a], p = h.pos[b];
    uint8_t *ga = w.gate_up + s * gb, *da = w.down + s * db, *hp = w.host_mem + p * (gb + db);
    cudaMemcpyAsync(h.scratch, ga, gb, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(h.scratch + gb, da, db, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(ga, hp, gb, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(da, hp + gb, db, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(hp, h.scratch, gb + db, cudaMemcpyDeviceToHost, st);
    h.slot[b] = s, h.pos[b] = -1, h.slot[a] = -1, h.pos[a] = p;
    h.at[a] = h.hdev + p * (gb + db), h.at[kMats + a] = h.at[a] + gb;
    h.at[b] = ga, h.at[kMats + b] = da;
    if (h.staging != nullptr) {
        h.sat[a] = h.staging + p * (gb + db), h.sat[kMats + a] = h.sat[a] + gb;
        h.sat[b] = ga, h.sat[kMats + b] = da;
    }
    h.in_host[a] = 1, h.in_host[b] = 0;
}

void moe_loan(MoeWeights& w, int e, uint8_t* slot, cudaStream_t st) {
    MoeHome& h = *w.home;
    if (e == kExperts || h.pos[e] < 0 || h.loan[e] != nullptr)
        throw std::runtime_error("moe_loan: a routed expert in host memory, not on loan");
    const uint64_t gb = gu_bytes(w.nl), db = dn_bytes(w.nl);
    cudaMemcpyAsync(slot, w.host_mem + h.pos[e] * (gb + db), gb + db, cudaMemcpyHostToDevice, st);
    h.loan[e] = slot;
    h.at[e] = slot, h.at[kMats + e] = slot + gb;
    h.in_host[e] = 0;
}

void moe_unloan(MoeWeights& w, int e) {
    MoeHome& h = *w.home;
    if (h.loan[e] == nullptr) throw std::runtime_error("moe_unloan: the expert is not on loan");
    const uint64_t gb = gu_bytes(w.nl), db = dn_bytes(w.nl);
    h.loan[e] = nullptr;
    h.at[e] = h.hdev + h.pos[e] * (gb + db), h.at[kMats + e] = h.at[e] + gb;
    h.in_host[e] = 1;
}

bool moe_loaned(const MoeWeights& w, int e) {
    return w.home != nullptr && w.home->loan[e] != nullptr;
}

void moe_commit(MoeWeights& w, cudaStream_t st) {
    MoeHome& h = *w.home;
    cudaMemcpyAsync(const_cast<const uint8_t**>(h.tab), h.at.data(), h.at.size() * sizeof(h.at[0]),
                    cudaMemcpyHostToDevice, st);
    if (h.stab != nullptr)
        cudaMemcpyAsync(const_cast<const uint8_t**>(h.stab), h.sat.data(), h.sat.size() * sizeof(h.sat[0]),
                        cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(h.flags, h.in_host.data(), kMats, cudaMemcpyHostToDevice, st);
    check("commit");
}

MoeWeights moe_staged(const MoeWeights& w) {
    if (w.gu_stage == nullptr) throw std::runtime_error("moe_staged: no staging tables");
    MoeWeights v = w;
    v.gu_at = w.gu_stage;
    v.dn_at = w.dn_stage;
    return v;
}

void moe_release(MoeWeights& w) {
    cudaFree(w.router);
    cudaFree(w.gate_up);
    cudaFree(w.down);
    cudaFree(const_cast<const uint8_t**>(w.gu_at));
    cudaFree(const_cast<const uint8_t**>(w.gu_stage));
    cudaFree(const_cast<uint8_t*>(w.in_host));
    cudaFreeHost(w.host_mem);
    w = MoeWeights{};
}

MoeScratch moe_alloc() {
    MoeScratch s{};
    s.logits = alloc<float>(4 * 16 * kMats);
    s.topk = alloc<int>(16 * kTopK);
    s.topw = alloc<float>(16 * kTopK);
    s.slot_of = alloc<int>(16 * kTopK);
    s.shw = alloc<float>(16);
    s.ids = alloc<int>(kMaxSlots);
    s.count = alloc<int>(1);
    s.gu = alloc<float>((size_t)kMaxSlots * 16 * 2 * kExpertFF);
    s.down = alloc<float>((size_t)kMaxSlots * 16 * kHidden);
    s.x.frag = alloc<uint4>(qact_frag_bytes(kHidden) / 16);
    s.x.scale = alloc<float4>(qact_scale_bytes(kHidden) / 16);
    s.h.frag = alloc<uint4>(kMaxSlots * qact_frag_bytes(kExpertFF) / 16);
    s.h.scale = alloc<float4>(kMaxSlots * qact_scale_bytes(kExpertFF) / 16);
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, hi);
    cudaEventCreateWithFlags(&s.fork, cudaEventDisableTiming);
    for (auto& e : s.join) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    check("streams");
    return s;
}

void moe_use_cpu(MoeScratch& s, int threads) {
    s.cpu = cpu_experts_open(threads);
    if (s.cpu == nullptr) throw std::runtime_error("moe: CPU experts need AVX2, FMA, F16C and AVX-VNNI");
    const CpuPass pass[2] = {{2 * kExpertFF, kHidden, 4, false}, {kHidden, kExpertFF, 1, true}};  // mmv_int8's splits
    for (auto& io : s.io)
        if (cudaHostAlloc(&io, sizeof(CpuIo), cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("moe: no pinned memory for the CPU experts");
    s.seq = alloc<uint32_t>(2);
    cudaMemset(s.seq, 0, 2 * sizeof(uint32_t));
    check("cpu experts");
    cpu_experts_watch(s.cpu, pass, s.io, 2);
}

void moe_free(MoeScratch& s) {
    cpu_experts_close(s.cpu);
    for (CpuIo* io : s.io)
        if (io != nullptr) cudaFreeHost(io);
    cudaFree(s.seq);
    for (void* p :
         {(void*)s.logits, (void*)s.topk, (void*)s.topw, (void*)s.slot_of, (void*)s.shw, (void*)s.ids, (void*)s.count,
          (void*)s.gu, (void*)s.down, (void*)s.x.frag, (void*)s.x.scale, (void*)s.h.frag, (void*)s.h.scale})
        cudaFree(p);
    cudaStreamDestroy(s.side);
    cudaEventDestroy(s.fork);
    for (auto e : s.join) cudaEventDestroy(e);
    s = MoeScratch{};
}

namespace {
// the window's slots, their matrices and activations into io: one set of activations (a.frag, n uint4 and a.scale,
// ns float4), or with per_slot a set for each slot in host memory (strides fs, ss)
__global__ void k_cpu_export(CpuIo* io, const int* ids, const int* count, const uint8_t* host, const uint8_t* const* at,
                             const int* slot_of, int T, QAct a, int n, int64_t fs, int ns, int64_t ss, bool per_slot) {
    const int nc = *count, tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
    if (blockIdx.x == 0) {
        for (int k = threadIdx.x; k < nc; k += blockDim.x) io->ids[k] = ids[k], io->host[k] = host[ids[k]];
        for (int k = threadIdx.x; k < nc; k += blockDim.x) io->at[k] = at[ids[k]];
        for (int i = threadIdx.x; i < T * kTopK; i += blockDim.x) io->slot_of[i] = slot_of[i];
        if (threadIdx.x == 0) io->T = T, io->count = nc;
    }
    // only the window's T tokens cross: a fragment [plane][kb][lane] holds token 8 plane + lane / 4, a scale [kb][row]
    // tokens row and row + 8
    uint4* f = reinterpret_cast<uint4*>(io->frag);
    float4* sc = reinterpret_cast<float4*>(io->scale);
    const int per_plane = n / 2;
    for (int k = 0; k < (per_slot ? nc : 1); ++k) {
        if (per_slot && !host[ids[k]]) continue;
        for (int i = tid; i < n; i += nt)
            if (i / per_plane * 8 + i % 32 / 4 < T) f[k * n + i] = a.frag[k * fs + i];
        for (int i = tid; i < ns; i += nt)
            if (i % 8 < T) sc[k * ns + i] = a.scale[k * ss + i];
    }
    __threadfence_system();
}

// a new seq for the CPU once the export is visible to it (system-scope release)
__global__ void k_cpu_publish(CpuIo* io, uint32_t* seq) {
    const uint32_t s = ++*seq;
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&io->seq), "r"(s) : "memory");
}

// until the CPU has done the pass of the last seq (system-scope acquire loads: never a cached copy)
__global__ void k_cpu_wait(const CpuIo* io, const uint32_t* seq) {
    const uint32_t s = *seq;
    for (uint32_t d = s - 1; d != s;)
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(d) : "l"(&io->done) : "memory");
}

// the CPU's outputs of the (token, slot) pairs routed to experts in host memory into y ([slot][16][rows])
__global__ void k_cpu_import(const CpuIo* io, const int* ids, const uint8_t* host, const int* slot_of, int rows,
                             float* y, int64_t y_stride) {
    const int t = blockIdx.x / kTopK, k = slot_of[blockIdx.x];
    if (!host[ids[k]]) return;
    const float4* src = reinterpret_cast<const float4*>(io->y + ((size_t)k * 16 + t) * rows);
    float4* dst = reinterpret_cast<float4*>(y + k * y_stride + (size_t)t * rows);
    for (int i = threadIdx.x; i < rows / 4; i += blockDim.x) dst[i] = __ldcv(src + i);
}

// mm over the batch, or with experts in host memory its VRAM pass on st beside its host pass on s.side (event join e):
// the GPU's, or with s.cpu the CPU's (cpu enqueues it on the stream given)
template <class MM, class CPU>
void split(MM mm, CPU cpu, const MoeWeights& w, MmvBatch b, MoeScratch& s, cudaEvent_t e, cudaStream_t st) {
    if (w.in_host == nullptr) {
        mm(b, st);
        return;
    }
    b.host = w.in_host;
    cudaEventRecord(s.fork, st);
    cudaStreamWaitEvent(s.side, s.fork, 0);
    b.pass = kVramPass;
    mm(b, st);
    b.pass = kHostPass;
    if (s.cpu != nullptr)
        cpu(s.side);
    else
        mm(b, s.side);
    cudaEventRecord(e, s.side);
    cudaStreamWaitEvent(st, e, 0);
}

// the CPU's host pass i: export, a new seq for the CPU's watcher, wait for it, import into y
void cpu_pass(MoeScratch& s, int i, const MoeWeights& w, const uint8_t* const* at, int T, const QAct& a, int K,
              int rows, bool per_slot, float* y, int64_t y_stride, cudaStream_t st) {
    if (!w.nl) throw std::runtime_error("moe: CPU experts read IQ4_NL experts only");
    const int n = (int)(qact_frag_bytes(K) / 16), ns = (int)(qact_scale_bytes(K) / 16);
    k_cpu_export<<<32, 256, 0, st>>>(s.io[i], s.ids, s.count, w.in_host, at, s.slot_of, T, a, n, per_slot ? n : 0, ns,
                                     per_slot ? ns : 0, per_slot);
    k_cpu_publish<<<1, 1, 0, st>>>(s.io[i], s.seq + i);
    k_cpu_wait<<<1, 1, 0, st>>>(s.io[i], s.seq + i);
    k_cpu_import<<<T * kTopK, 256, 0, st>>>(s.io[i], s.ids, w.in_host, s.slot_of, rows, y, y_stride);
    check("cpu pass");
}
}  // namespace

void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st) {
    if (T < 1 || T > 16) throw std::runtime_error("moe_forward: 1 to 16 tokens");
    const int slots = T * kTopK + 1;
    k_router<<<dim3((kMats + 7) / 8, kRouterChunks), 256, 0, st>>>(w.router, x, T, s.logits);
    k_route<<<1, 512, 0, st>>>(s.logits, T, s.topk, s.topw, s.shw, s.ids, s.count, s.slot_of);
    check("route");
    quantize_act(x, T, kHidden, s.x, st);
    MmvBatch b{};
    b.ids = s.ids;
    b.count = s.count;
    b.y_stride = 16 * 2 * kExpertFF;
    b.at = w.gu_at;
    const auto mm = w.nl ? mmv_iq4nl_batch : mmv_iq4xs_batch;
    split([&](const MmvBatch& bb, cudaStream_t ss) { mm(w.gate_up, 2 * kExpertFF, kHidden, s.x, s.gu, bb, slots, ss); },
          [&](cudaStream_t ss) {
              cpu_pass(s, 0, w, w.gu_at, T, s.x, kHidden, 2 * kExpertFF, false, s.gu, b.y_stride, ss);
          },
          w, b, s, s.join[0], st);
    quantize_act_batch(s.gu, T, kExpertFF, s.h, s.count, slots, 16 * 2 * kExpertFF, true, st);
    MmvBatch bd = b;
    bd.frag_stride = qact_frag_bytes(kExpertFF) / 16;
    bd.scale_stride = qact_scale_bytes(kExpertFF) / 16;
    bd.y_stride = 16 * kHidden;
    bd.at = w.dn_at;
    split(
        [&](const MmvBatch& bb, cudaStream_t ss) { mm(w.down, kHidden, kExpertFF, s.h, s.down, bb, slots, ss); },
        [&](cudaStream_t ss) { cpu_pass(s, 1, w, w.dn_at, T, s.h, kExpertFF, kHidden, true, s.down, bd.y_stride, ss); },
        w, bd, s, s.join[1], st);
    if (y != nullptr) moe_combine(s, T, y, st);
}

MoeChunk moe_chunk_alloc(int cap) {
    if (cap < kMaxChunk || cap % kMaxChunk != 0) throw std::runtime_error("moe_chunk_alloc: a multiple of kMaxChunk");
    MoeChunk s{};
    s.cap = cap;
    const int slots = chunk_slots(cap);
    s.xh = alloc<uint2>((size_t)cap / 16 * 2 * (kHidden / 16) * 32);
    s.logits = alloc<float>((size_t)kRouterChunks * kMaxChunk * kMats);
    s.topk = alloc<int>(cap * kTopK);
    s.topw = alloc<float>(cap * kTopK);
    s.shw = alloc<float>(cap);
    s.mat = alloc<int>(slots);
    s.ntok = alloc<int>(slots);
    s.tok = alloc<int>(slots * 16);
    s.pair = alloc<int>(slots * 16);
    s.count = alloc<int>(1);
    s.out = alloc<float>((size_t)cap * (kTopK + 1) * kHidden);
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 9) s.act = alloc<uint2>(slots * experts_act_bytes() / sizeof(uint2));
    return s;
}

std::vector<std::pair<void*, uint64_t>> moe_chunk_tail(const MoeChunk& s) {
    if (s.cap == kMaxChunk) return {};
    const uint64_t row = (uint64_t)(kTopK + 1) * kHidden * sizeof(float), win = 2 * (kHidden / 16) * 32 * sizeof(uint2);
    std::vector<std::pair<void*, uint64_t>> t = {
        {s.out + (size_t)kMaxChunk * (kTopK + 1) * kHidden, (uint64_t)(s.cap - kMaxChunk) * row},
        {s.xh + (size_t)kMaxChunk / 16 * win / sizeof(uint2), (uint64_t)(s.cap - kMaxChunk) / 16 * win}};
    if (s.act != nullptr)
        t.push_back({s.act + (size_t)kMaxChunkSlots * experts_act_bytes() / sizeof(uint2),
                     (uint64_t)(chunk_slots(s.cap) - kMaxChunkSlots) * experts_act_bytes()});
    return t;
}

void moe_chunk_free(MoeChunk& s) {
    for (void* p : {(void*)s.xh, (void*)s.logits, (void*)s.topk, (void*)s.pair, (void*)s.topw, (void*)s.shw,
                    (void*)s.mat, (void*)s.ntok, (void*)s.tok, (void*)s.count, (void*)s.out, (void*)s.act})
        cudaFree(p);
    s = MoeChunk{};
}

void moe_forward_chunk(const MoeWeights& w, const float* x, int n, MoeChunk& s, float* y, cudaStream_t st) {
    if (n < 1 || n > s.cap) throw std::runtime_error("moe_forward_chunk: 1 to cap tokens");
    for (int t0 = 0; t0 < n; t0 += kMaxChunk) {
        const int m = std::min(kMaxChunk, n - t0);
        k_router_chunk<<<dim3((kMats + 7) / 8, kRouterChunks, (m + 63) / 64), 256, 0, st>>>(
            w.router, x + (size_t)t0 * kHidden, m, s.logits);
        k_route_chunk<<<(m + 7) / 8, 256, 0, st>>>(s.logits, m, s.topk + t0 * kTopK, s.topw + t0 * kTopK, s.shw + t0);
    }
    check("chunk route");
    prep_h(x, n, kHidden, s.xh, st);
    k_group<<<1, 1024, 0, st>>>(s.topk, n, s.mat, s.ntok, s.tok, s.pair, s.count);
    experts_chunk(w, s.xh, s.mat, s.count, s.ntok, s.tok, s.pair, chunk_slots(std::max(n, kMaxChunk)), s.out, s.act,
                  st);
    k_combine_chunk<<<dim3(kHidden / 256, n), 256, 0, st>>>(s.out, s.topw, s.shw, y);
    check("chunk combine");
}

void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st) {
    k_combine<<<dim3(kHidden / 256, T), 256, 0, st>>>(s.down, s.topw, s.slot_of, s.shw, s.count, y);
    check("combine");
}

}  // namespace q4
