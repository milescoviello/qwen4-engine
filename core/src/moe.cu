#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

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

// warp t: softmax over 256, the 8 largest (lower id on ties), renormalized; then the union of the window's experts
// in id order with the shared expert last, and each (token, k)'s slot in it
__global__ void k_route(const float* __restrict__ partial, int T, int* topk, float* topw, float* shw, int* ids,
                        int* count, int* slot_of) {
    __shared__ int used[kExperts], pos[kExperts], tk[16 * kTopK], wsum[kExperts / 32];
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < kExperts) used[threadIdx.x] = 0;
    __syncthreads();
    if (t < T) {
        auto logit = [&](int e) {
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < kRouterChunks; ++c) v += partial[((int64_t)c * 16 + t) * kMats + e];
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
        float sel[kTopK], sum = 0.0f;
        int id[kTopK];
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
            sel[k] = bv / z;
            id[k] = bi;
            sum += sel[k];
            if ((bi & 31) == lane) p[bi >> 5] = -1.0f;
        }
        if (lane < kTopK) {
            topk[t * kTopK + lane] = tk[t * kTopK + lane] = id[lane];
            topw[t * kTopK + lane] = sel[lane] / sum;
            used[id[lane]] = 1;
        }
        if (lane == 0) shw[t] = 1.0f / (1.0f + expf(-logit(kExperts)));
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

template <class P>
P* alloc(size_t n) {
    P* p;
    if (cudaMalloc(&p, n * sizeof(P)) != cudaSuccess) throw std::runtime_error("moe: out of VRAM");
    cudaMemset(p, 0, n * sizeof(P));
    return p;
}

}  // namespace

MoeWeights moe_prepare(const MoeRaw& r, cudaStream_t st) {
    const uint64_t rb_h = kHidden / 256 * 136, rb_f = kExpertFF / 256 * 136;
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
    w.gate_up = alloc<uint8_t>(tiled_iq4xs_bytes((int64_t)kMats * 2 * kExpertFF, kHidden));
    w.down = alloc<uint8_t>(tiled_iq4xs_bytes((int64_t)kMats * kHidden, kExpertFF));
    tile_iq4xs(gu_raw, (int64_t)kMats * 2 * kExpertFF, kHidden, w.gate_up, st);
    tile_iq4xs(dn_raw, (int64_t)kMats * kHidden, kExpertFF, w.down, st);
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
    s.shw = alloc<float>(16);
    s.ids = alloc<int>(kMaxSlots);
    s.count = alloc<int>(1);
    s.gu = alloc<float>((size_t)kMaxSlots * 16 * 2 * kExpertFF);
    s.down = alloc<float>((size_t)kMaxSlots * 16 * kHidden);
    s.x.frag = alloc<uint4>(qact_frag_bytes(kHidden) / 16);
    s.x.scale = alloc<float4>(qact_scale_bytes(kHidden) / 16);
    s.h.frag = alloc<uint4>(kMaxSlots * qact_frag_bytes(kExpertFF) / 16);
    s.h.scale = alloc<float4>(kMaxSlots * qact_scale_bytes(kExpertFF) / 16);
    return s;
}

void moe_free(MoeScratch& s) {
    for (void* p :
         {(void*)s.logits, (void*)s.topk, (void*)s.topw, (void*)s.slot_of, (void*)s.shw, (void*)s.ids, (void*)s.count,
          (void*)s.gu, (void*)s.down, (void*)s.x.frag, (void*)s.x.scale, (void*)s.h.frag, (void*)s.h.scale})
        cudaFree(p);
    s = MoeScratch{};
}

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
    mmv_iq4xs_batch(w.gate_up, 2 * kExpertFF, kHidden, s.x, s.gu, b, slots, st);
    quantize_act_batch(s.gu, T, kExpertFF, s.h, s.count, slots, 16 * 2 * kExpertFF, true, st);
    MmvBatch bd = b;
    bd.frag_stride = qact_frag_bytes(kExpertFF) / 16;
    bd.scale_stride = qact_scale_bytes(kExpertFF) / 16;
    bd.y_stride = 16 * kHidden;
    mmv_iq4xs_batch(w.down, kHidden, kExpertFF, s.h, s.down, bd, slots, st);
    if (y != nullptr) moe_combine(s, T, y, st);
}

void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st) {
    k_combine<<<dim3(kHidden / 256, T), 256, 0, st>>>(s.down, s.topw, s.slot_of, s.shw, s.count, y);
    check("combine");
}

}  // namespace q4
