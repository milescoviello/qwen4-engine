#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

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

// warp t: route_token; then the union of the window's experts in id order with the shared expert last, each slot's
// tokens in order (ntok, rows: the shared expert's every token), and each (token, k)'s slot and row in it as
// slot * 16 + row
__global__ void k_route(const float* __restrict__ partial, int T, int* topk, float* topw, float* shw, int* ids,
                        int* count, int* slot_of, int* ntok, int* rows, uint32_t* hits) {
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
            *count = n + 1;
            ntok[n] = T;
            for (int r = 0; r < T; ++r) rows[16 * n + r] = r;
        }
    }
    __syncthreads();
    // an expert's slot takes its tokens in order: thread e walks the window's picks
    if (e < kExperts && used[e]) {
        int r = 0;
        for (int i = 0; i < T * kTopK; ++i)
            if (tk[i] == e) {
                rows[16 * pos[e] + r] = i / kTopK;
                slot_of[i] = 16 * pos[e] + r++;
            }
        ntok[pos[e]] = r;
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

// y[t][i] = sum_k w[t][k] down[slot_of[t][k]][i] + shw[t] down[shared][t][i], k in top-k order (slot_of: slot * 16
// + row)
__global__ void k_combine(const float* __restrict__ down, const float* __restrict__ topw,
                          const int* __restrict__ slot_of, const float* __restrict__ shw, const int* __restrict__ count,
                          float* __restrict__ y) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) a += topw[t * kTopK + k] * down[(int64_t)slot_of[t * kTopK + k] * kHidden + i];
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

}  // namespace

MoeWeights moe_prepare(const MoeRaw& r, cudaStream_t st) {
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
    return w;
}

void moe_release(MoeWeights& w) {
    cudaFree(w.router);
    cudaFree(w.gate_up);
    cudaFree(w.down);
    w = MoeWeights{};
}

MoeScratch moe_alloc() {
    MoeScratch s{};
    s.logits = alloc<float>(4 * 16 * kMats);
    s.topk = alloc<int>(16 * kTopK);
    s.topw = alloc<float>(16 * kTopK);
    s.slot_of = alloc<int>(16 * kTopK);
    s.ntok = alloc<int>(kMaxSlots);
    s.rows = alloc<int>(kMaxSlots * 16);
    s.shw = alloc<float>(16);
    s.ids = alloc<int>(kMaxSlots);
    s.count = alloc<int>(1);
    s.gu = alloc<float>((size_t)kMaxSlots * 16 * 2 * kExpertFF);
    s.down = alloc<float>((size_t)kMaxSlots * 16 * kHidden);
    s.x.frag = alloc<uint4>(kMaxSlots * qact_frag_bytes(kHidden) / 16);
    s.x.scale = alloc<float4>(kMaxSlots * qact_scale_bytes(kHidden) / 16);
    s.h.frag = alloc<uint4>(kMaxSlots * qact_frag_bytes(kExpertFF) / 16);
    s.h.scale = alloc<float4>(kMaxSlots * qact_scale_bytes(kExpertFF) / 16);
    return s;
}

void moe_free(MoeScratch& s) {
    for (void* p : {(void*)s.logits, (void*)s.topk, (void*)s.topw, (void*)s.slot_of, (void*)s.ntok, (void*)s.rows,
                    (void*)s.shw, (void*)s.ids, (void*)s.count, (void*)s.gu, (void*)s.down, (void*)s.x.frag,
                    (void*)s.x.scale, (void*)s.h.frag, (void*)s.h.scale})
        cudaFree(p);
    s = MoeScratch{};
}

void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st) {
    if (T < 1 || T > 16) throw std::runtime_error("moe_forward: 1 to 16 tokens");
    const int slots = T * kTopK + 1;
    k_router<<<dim3((kMats + 7) / 8, kRouterChunks), 256, 0, st>>>(w.router, x, T, s.logits);
    k_route<<<1, 512, 0, st>>>(s.logits, T, s.topk, s.topw, s.shw, s.ids, s.count, s.slot_of, s.ntok, s.rows, w.hits);
    check("route");
    // each slot multiplies only its own tokens' rows (most experts hold a few: the one-plane kernel)
    quantize_act_gather(x, kHidden, s.x, s.rows, s.ntok, s.count, slots, st);
    MmvBatch b{};
    b.ids = s.ids;
    b.count = s.count;
    b.ntok = s.ntok;
    b.frag_stride = qact_frag_bytes(kHidden) / 16;
    b.scale_stride = qact_scale_bytes(kHidden) / 16;
    b.y_stride = 16 * 2 * kExpertFF;
    const auto mm = w.nl ? mmv_iq4nl_batch : mmv_iq4xs_batch;
    mm(w.gate_up, 2 * kExpertFF, kHidden, s.x, s.gu, b, slots, st);
    quantize_act_batch(s.gu, 16, kExpertFF, s.h, s.count, slots, 16 * 2 * kExpertFF, true, st, s.ntok);
    MmvBatch bd = b;
    bd.frag_stride = qact_frag_bytes(kExpertFF) / 16;
    bd.scale_stride = qact_scale_bytes(kExpertFF) / 16;
    bd.y_stride = 16 * kHidden;
    mm(w.down, kHidden, kExpertFF, s.h, s.down, bd, slots, st);
    if (y != nullptr) moe_combine(s, T, y, st);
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
    s.tok = alloc<int>(kMaxChunkSlots * 16);
    s.pair = alloc<int>(kMaxChunkSlots * 16);
    s.count = alloc<int>(1);
    s.out = alloc<float>((size_t)kMaxChunk * (kTopK + 1) * kHidden);
    return s;
}

void moe_chunk_free(MoeChunk& s) {
    for (void* p : {(void*)s.xh, (void*)s.logits, (void*)s.topk, (void*)s.pair, (void*)s.topw, (void*)s.shw,
                    (void*)s.mat, (void*)s.ntok, (void*)s.tok, (void*)s.count, (void*)s.out})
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
    experts_chunk(w, s.xh, s.mat, s.count, s.ntok, s.tok, s.pair, kMaxChunkSlots, s.out, st);
    k_combine_chunk<<<dim3(kHidden / 256, n), 256, 0, st>>>(s.out, s.topw, s.shw, y);
    check("chunk combine");
}

void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st) {
    k_combine<<<dim3(kHidden / 256, T), 256, 0, st>>>(s.down, s.topw, s.slot_of, s.shw, s.count, y);
    check("combine");
}

}  // namespace q4
