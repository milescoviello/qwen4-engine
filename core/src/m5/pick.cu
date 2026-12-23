#include <cfloat>
#include <climits>

#include "gemm.cuh"
#include "geo.hpp"
#include "kern.cuh"

namespace m5 {

using namespace geo;

namespace {

// the parts joined in a fixed order: the same token as one pass
constexpr int TOP_PARTS = 64;
__device__ float g_top_v[TOP_PARTS], g_top_s[TOP_PARTS];
__device__ int g_top_i[TOP_PARTS];

__device__ __forceinline__ void best_of(float& bv, int& bi, float v2, int i2) {
    if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
}

__global__ void __launch_bounds__(1024) k_top_parts(const float* x, int n, const int* nd) {
    if (nd) n = *nd;
    const int per = (n + TOP_PARTS - 1) / TOP_PARTS, lo = blockIdx.x * per, hi = min(n, lo + per);
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) best_of(bv, bi, x[i], i);
    __shared__ float pv[32], ps[32];
    __shared__ int pi[32];
    for (int o = 16; o; o >>= 1)
        best_of(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    if ((threadIdx.x & 31) == 0) pv[threadIdx.x >> 5] = bv, pi[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = pv[threadIdx.x], bi = pi[threadIdx.x];
        for (int o = 16; o; o >>= 1)
            best_of(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
        if (threadIdx.x == 0) pv[0] = bv, pi[0] = bi;
    }
    __syncthreads();
    const float m = pv[0];
    float s = 0.f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) s += __expf(x[i] - m);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) ps[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < 32; ++w) t += ps[w];
        g_top_v[blockIdx.x] = m, g_top_i[blockIdx.x] = pi[0], g_top_s[blockIdx.x] = t;
    }
}

__global__ void k_top_join(int* out, float* p, const int* ids) {
    if (threadIdx.x != 0) return;
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int k = 0; k < TOP_PARTS; ++k) best_of(bv, bi, g_top_v[k], g_top_i[k]);
    *out = ids ? ids[bi] : bi;
    if (p) {
        float s = 0.f;
        for (int k = 0; k < TOP_PARTS; ++k) s += g_top_s[k] * __expf(g_top_v[k] - bv);
        *p = 1.f / s;
    }
}

constexpr int TOPN_PART = 4096, TOPN_PARTS = V / TOPN_PART, TOPN_THREADS = 512;
static_assert(V % TOPN_PART == 0 && TOPN_PARTS * TOP_N == TOP_N_CAND, "a row's parts and their candidates");

__device__ __forceinline__ bool ranks_before(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

template <int N>
__device__ void sort_ranked(float* v, int* id) {
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < N; i += TOPN_THREADS) {
                const int l = i ^ j;
                if (l <= i) continue;
                const bool swap =
                    (i & k) == 0 ? ranks_before(v[l], id[l], v[i], id[i]) : ranks_before(v[i], id[i], v[l], id[l]);
                if (swap) {
                    const float tv = v[i];
                    const int ti = id[i];
                    v[i] = v[l], id[i] = id[l], v[l] = tv, id[l] = ti;
                }
            }
            __syncthreads();
        }
}

__global__ void __launch_bounds__(TOPN_THREADS) k_topn_parts(const float* x, float* cv, int* ci) {
    __shared__ float v[TOPN_PART];
    __shared__ int id[TOPN_PART];
    const int row = blockIdx.x, base = blockIdx.y * TOPN_PART;
    for (int i = threadIdx.x; i < TOPN_PART; i += TOPN_THREADS)
        v[i] = x[uint64_t(row) * V + base + i], id[i] = base + i;
    __syncthreads();
    sort_ranked<TOPN_PART>(v, id);
    const uint64_t o = (uint64_t(row) * TOPN_PARTS + blockIdx.y) * TOP_N;
    if (threadIdx.x < TOP_N) cv[o + threadIdx.x] = v[threadIdx.x], ci[o + threadIdx.x] = id[threadIdx.x];
}

__global__ void __launch_bounds__(TOPN_THREADS)
    k_topn_parts_listed(const float* x, const int* n, const int* ids, float* cv, int* ci) {
    __shared__ float v[TOPN_PART];
    __shared__ int id[TOPN_PART];
    const int base = blockIdx.y * TOPN_PART, m = *n;
    for (int i = threadIdx.x; i < TOPN_PART; i += TOPN_THREADS) {
        const bool in = base + i < m;
        v[i] = in ? x[base + i] : -INFINITY;
        id[i] = in ? ids[base + i] : INT_MAX;
    }
    __syncthreads();
    sort_ranked<TOPN_PART>(v, id);
    const uint64_t o = uint64_t(blockIdx.y) * TOP_N;
    if (threadIdx.x < TOP_N) cv[o + threadIdx.x] = v[threadIdx.x], ci[o + threadIdx.x] = id[threadIdx.x];
}

__global__ void __launch_bounds__(TOPN_THREADS) k_topn_join(const float* cv, const int* ci, float* tv, int* ti) {
    constexpr int N = TOPN_PARTS * TOP_N;
    __shared__ float v[N];
    __shared__ int id[N];
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < N; i += TOPN_THREADS)
        v[i] = cv[uint64_t(row) * N + i], id[i] = ci[uint64_t(row) * N + i];
    __syncthreads();
    sort_ranked<N>(v, id);
    if (threadIdx.x < TOP_N)
        tv[row * TOP_N + threadIdx.x] = v[threadIdx.x], ti[row * TOP_N + threadIdx.x] = id[threadIdx.x];
}

// disjoint groups' maxima: the TOP_N-th largest of them is at most the TOP_N-th largest score, so the bound never
// passes over a row the rough scores rank in the top TOP_N
constexpr int ROUGH_GROUPS = 1024, ROUGH_GROUP = V / ROUGH_GROUPS;
__global__ void __launch_bounds__(TOPN_THREADS)
    k_rough_bound(const float* scores, float margin, float* bound, int* count) {
    __shared__ float v[ROUGH_GROUPS];
    __shared__ int id[ROUGH_GROUPS];
    const float* s = scores + uint64_t(blockIdx.x) * V;
    for (int g = threadIdx.x; g < ROUGH_GROUPS; g += TOPN_THREADS) {
        float m = -INFINITY;
        for (int i = 0; i < ROUGH_GROUP; ++i) m = fmaxf(m, s[g * ROUGH_GROUP + i]);
        v[g] = m, id[g] = g;
    }
    __syncthreads();
    sort_ranked<ROUGH_GROUPS>(v, id);
    if (threadIdx.x == 0) bound[blockIdx.x] = v[TOP_N - 1] - margin, count[blockIdx.x] = 0;
}

__global__ void k_rough_rows(const float* scores, const float* bound, int* ids, int* count) {
    const int t = blockIdx.y, lane = threadIdx.x & 31;
    const float* s = scores + uint64_t(t) * V;
    const float b = bound[t];
    for (int i = blockIdx.x * TOPN_PART + threadIdx.x; i < int(blockIdx.x + 1) * TOPN_PART; i += blockDim.x) {
        const bool in = s[i] >= b;
        const unsigned mask = __ballot_sync(0xffffffffu, in);
        if (mask == 0) continue;
        int at = lane == 0 ? atomicAdd(count + t, __popc(mask)) : 0;
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(mask & ((1u << lane) - 1));
        if (in && at < ROUGH_CAP) ids[t * ROUGH_CAP + at] = i;
    }
}

}  // namespace

void rough_top_n(const RoughHead& h, const float* x, int xs, int T, float* top_v, int* top_i, cudaStream_t st) {
    static_assert(ROUGH_CAP <= TOPN_PART, "one part sorts a row's candidates");
    quant8(x, xs, h.x, h.x_scale, E, T, st);
    rough_scores(h.rough, h.x, h.x_scale, h.scores, V, T, st);
    k_rough_bound<<<T, TOPN_THREADS, 0, st>>>(h.scores, h.margin, h.bound, h.count);
    k_rough_rows<<<dim3(TOPN_PARTS, T), 256, 0, st>>>(h.scores, h.bound, h.ids, h.count);
    for (int t = 0; t < T; ++t) {
        const int* ids = h.ids + t * ROUGH_CAP;
        mv_rows(h.exact, ids, h.count + t, ROUGH_CAP, x + size_t(t) * xs, h.y + t * ROUGH_CAP, st);
        k_topn_parts_listed<<<1, TOPN_THREADS, 0, st>>>(h.y + t * ROUGH_CAP, h.count + t, ids, top_v + t * TOP_N,
                                                        top_i + t * TOP_N);
    }
}

void top_n(const float* x, int rows, float* cand_v, int* cand_i, float* top_v, int* top_i, cudaStream_t st) {
    k_topn_parts<<<dim3(rows, TOPN_PARTS), TOPN_THREADS, 0, st>>>(x, cand_v, cand_i);
    k_topn_join<<<rows, TOPN_THREADS, 0, st>>>(cand_v, cand_i, top_v, top_i);
}

void top_n_listed(const float* x, const int* n, const int* ids, float* cand_v, int* cand_i, float* top_v, int* top_i,
                  cudaStream_t st) {
    k_topn_parts_listed<<<dim3(1, TOPN_PARTS), TOPN_THREADS, 0, st>>>(x, n, ids, cand_v, cand_i);
    k_topn_join<<<1, TOPN_THREADS, 0, st>>>(cand_v, cand_i, top_v, top_i);
}

void argmax(const float* x, int n, int* out, cudaStream_t st) {
    k_top_parts<<<TOP_PARTS, 1024, 0, st>>>(x, n, nullptr);
    k_top_join<<<1, 32, 0, st>>>(out, nullptr, nullptr);
}
void top_prob(const float* x, int n, int* out, float* p, cudaStream_t st) {
    k_top_parts<<<TOP_PARTS, 1024, 0, st>>>(x, n, nullptr);
    k_top_join<<<1, 32, 0, st>>>(out, p, nullptr);
}
void top_prob_listed(const float* x, const int* n, const int* ids, int* out, float* p, cudaStream_t st) {
    k_top_parts<<<TOP_PARTS, 1024, 0, st>>>(x, 0, n);
    k_top_join<<<1, 32, 0, st>>>(out, p, ids);
}

}  // namespace m5
