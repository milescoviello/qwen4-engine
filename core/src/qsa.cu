#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "ops.cuh"
#include "qsa.cuh"

namespace q4 {
namespace {

using namespace geo;
using qsa::BINS;
using qsa::TOP;

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qsa ") + w + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}
// inclusive prefix sum over the block (a multiple of 32 threads), and the block's total
__device__ uint32_t scan_incl(uint32_t v, uint32_t& total) {
    __shared__ uint32_t ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) ws[w] = v;
    __syncthreads();
    if (w == 0) {
        uint32_t x = lane < nw ? ws[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += n;
        }
        ws[lane] = x;
    }
    __syncthreads();
    if (w > 0) v += ws[w - 1];
    total = ws[nw - 1];
    __syncthreads();
    return v;
}

constexpr int SEL_THREADS = 1024;

// Scores of the complete pools g < (pos + T) / 4 for the window's tokens, while some token sees more than TOP: warps
// take 32 pools at a time (a lane each) through 32-dim slices staged in shared memory, against the TT tokens' queries
// (zero past T). Each token's scores also land in a block histogram of their top bits, added to the global one.
constexpr int SC_THREADS = 256, SC_TILE = 33 * 32;
template <int TT>
__global__ void __launch_bounds__(SC_THREADS)
    k_qsa_score(const float* __restrict__ iq, const float* __restrict__ pooled, const int* pos_dev, int T,
                float* __restrict__ score, uint32_t* __restrict__ hist, int ld) {
    const int pos = *pos_dev, gB = (pos + T) / IGROUP;
    if (gB <= TOP) return;
    extern __shared__ float sm[];
    float* q = sm;
    uint32_t* h = reinterpret_cast<uint32_t*>(q + TT * IH * ID);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* tw = reinterpret_cast<float*>(h + TT * BINS) + warp * SC_TILE;
    for (int i = threadIdx.x; i < TT * IH * ID; i += SC_THREADS) q[i] = i < T * IH * ID ? iq[i] : 0.0f;
    for (int i = threadIdx.x; i < TT * BINS; i += SC_THREADS) h[i] = 0;
    __syncthreads();
    const float scale = rsqrtf((float)ID);
    const int ntile = (gB + 31) / 32;
    for (int tl = blockIdx.x * (SC_THREADS / 32) + warp; tl < ntile; tl += gridDim.x * (SC_THREADS / 32)) {
        const int g0 = tl * 32, g = g0 + lane;
        float acc[TT * IH];
#pragma unroll
        for (int a = 0; a < TT * IH; ++a) acc[a] = 0.0f;
        for (int dc = 0; dc < ID; dc += 32) {
            __syncwarp();
#pragma unroll 8
            for (int i = 0; i < 32; ++i)
                tw[lane * 33 + i] = g0 + i < gB ? pooled[(int64_t)(g0 + i) * ID + dc + lane] : 0.0f;
            __syncwarp();
#pragma unroll 2
            for (int d = 0; d < 32; d += 4) {
                const float k0 = tw[d * 33 + lane], k1 = tw[(d + 1) * 33 + lane], k2 = tw[(d + 2) * 33 + lane],
                            k3 = tw[(d + 3) * 33 + lane];
#pragma unroll
                for (int a = 0; a < TT * IH; ++a) {
                    const float4 qv = *reinterpret_cast<const float4*>(q + a * ID + dc + d);
                    acc[a] = fmaf(qv.w, k3, fmaf(qv.z, k2, fmaf(qv.y, k1, fmaf(qv.x, k0, acc[a]))));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const bool vis = t < T && g < (pos + t + 1) / IGROUP;
            float s = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IH; ++hh) s += fmaxf(acc[t * IH + hh], 0.0f);
            s *= scale;
            const uint32_t b = vis ? __float_as_uint(s) >> 22 : BINS;
            const uint32_t peers = __match_any_sync(0xffffffffu, b);
            if (vis) {
                score[(int64_t)t * ld + g] = s;
                if (lane == __ffs(peers) - 1) atomicAdd(&h[t * BINS + b], __popc(peers));
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * BINS; i += SC_THREADS)
        if (h[i] != 0) atomicAdd(&hist[i], h[i]);
}

// The union in pool order, by one block of SEL_THREADS: the marked pools below the window's first partial pool (a
// contiguous run of `any` words a thread, placed by a block scan of their counts), then the window's own pools; it
// takes each pool's token mask and leaves sel and any zero.
__device__ void qsa_union(uint32_t* __restrict__ sel, uint32_t* __restrict__ any, int pos, int T, QsaUnion u) {
    const int gA = (pos + 1) / IGROUP, gB = (pos + T) / IGROUP;
    const int nw = (gA + 31) / 32, per = (nw + SEL_THREADS - 1) / SEL_THREADS;
    const int w0 = min((int)threadIdx.x * per, nw), w1 = min(w0 + per, nw);
    auto word = [&](int w) {
        const uint32_t x = __ldcg(any + w);
        return w == gA / 32 ? x & ((1u << (gA % 32)) - 1) : x;
    };
    uint32_t c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(word(w));
    uint32_t total;
    uint32_t at = scan_incl(c, total) - c;
    for (int w = w0; w < w1; ++w)
        for (uint32_t x = word(w); x != 0; x &= x - 1) u.pools[at++] = 32 * w + __ffs(x) - 1;
    __syncthreads();
    const int nu = (int)total + gB - gA + 1;
    for (int i = threadIdx.x; i < nu; i += SEL_THREADS) {
        const int g = i < (int)total ? u.pools[i] : gA + i - (int)total;
        if (i >= (int)total) u.pools[i] = g;
        u.masks[i] = __ldcg(sel + g);
        sel[g] = 0;
    }
    for (int w = threadIdx.x; w <= gB / 32; w += SEL_THREADS) any[w] = 0;
    if (threadIdx.x == 0) *u.count = nu;
}

// Token blockIdx.x's TOP pools, once some window token sees more than TOP: the histogram's boundary bin, the pools
// above it marked and those in it collected as 64-bit keys (score bits, then the complement of the pool so ties go to
// the lower pool), then radix rounds of 8 bits over the collected keys until the boundary digit's pools are exactly
// the ones still needed. Marks set the token's bit in sel[g] and the pool's bit in any; the last block to finish
// builds the union.
__global__ void __launch_bounds__(SEL_THREADS)
    k_qsa_select(const float* __restrict__ score, uint32_t* __restrict__ hist, uint64_t* __restrict__ cand,
                 uint32_t* __restrict__ sel, uint32_t* __restrict__ any, uint32_t* done, const int* pos_dev, int T,
                 int ld, QsaUnion u) {
    const int t = blockIdx.x, pos = *pos_dev, n = (pos + t + 1) / IGROUP, gB = (pos + T) / IGROUP;
    if (gB <= TOP) return;
    const uint32_t bit = 1u << t;
    auto mark = [&](int g) {
        atomicOr(&sel[g], bit);
        atomicOr(&any[g >> 5], 1u << (g & 31));
    };
    uint32_t* hr = hist + (int64_t)t * BINS;
    __shared__ uint32_t cnt[256];
    __shared__ uint32_t s_dig, s_need, s_cnt;
    __shared__ int s_m;
    __shared__ bool s_last;
    uint32_t total;
    if (n <= TOP) {
        for (int g = threadIdx.x; g < n; g += SEL_THREADS) mark(g);
        for (int b = threadIdx.x; b < BINS; b += SEL_THREADS) hr[b] = 0;
    } else {
        {
            const int b = BINS - 1 - (int)threadIdx.x;
            const uint32_t c = b >= 0 ? hr[b] : 0;
            if (b >= 0) hr[b] = 0;
            const uint32_t cum = scan_incl(c, total);
            if (b >= 0 && cum >= TOP && cum - c < TOP) s_dig = b, s_need = TOP - (cum - c);
            if (threadIdx.x == 0) s_m = 0;
            __syncthreads();
        }
        const uint32_t b1 = s_dig;
        const float* sr = score + (int64_t)t * ld;
        uint64_t* cr = cand + (int64_t)t * ld;
        for (int g = threadIdx.x; g < n; g += SEL_THREADS) {
            const uint32_t v = __float_as_uint(sr[g]), d = v >> 22;
            if (d > b1)
                mark(g);
            else if (d == b1)
                cr[atomicAdd(&s_m, 1)] = (uint64_t)v << 32 | (0xffffffffu - (uint32_t)g);
        }
        __syncthreads();
        const int m = s_m;
        uint32_t need = s_need;
        uint64_t prefix = b1;
        for (int lo = 54; need > 0;) {
            const int sh = lo > 8 ? lo - 8 : 0;
            const uint64_t dm = (1ull << (lo - sh)) - 1;
            if (threadIdx.x < 256) cnt[threadIdx.x] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < m; i += SEL_THREADS) {
                const uint64_t k = cr[i];
                if (k >> lo == prefix) atomicAdd(&cnt[(k >> sh) & dm], 1u);
            }
            __syncthreads();
            const int dg = 255 - (int)threadIdx.x;
            const uint32_t c = dg >= 0 ? cnt[dg] : 0;
            const uint32_t cum = scan_incl(c, total);
            if (dg >= 0 && cum >= need && cum - c < need) s_dig = dg, s_need = need - (cum - c), s_cnt = c;
            __syncthreads();
            const uint32_t bd = s_dig;
            const bool all = s_cnt == s_need;
            for (int i = threadIdx.x; i < m; i += SEL_THREADS) {
                const uint64_t k = cr[i];
                if (k >> lo != prefix) continue;
                const uint32_t d = (uint32_t)((k >> sh) & dm);
                if (d > bd || (all && d == bd)) mark((int)(0xffffffffu - (uint32_t)k));
            }
            need = all ? 0 : s_need;
            prefix = prefix << (lo - sh) | bd;
            lo = sh;
            __syncthreads();
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(done, 1u) == (uint32_t)T - 1;
    }
    __syncthreads();
    if (!s_last) return;
    qsa_union(sel, any, pos, T, u);
    if (threadIdx.x == 0) *done = 0;
}

// pools in the window's union: while no token sees more than TOP it is every pool to (pos + T) / 4, left implicit
__device__ __forceinline__ int union_size(const QsaUnion& u, int pos, int T) {
    return (pos + T) / IGROUP <= TOP ? (pos + T) / IGROUP + 1 : *u.count;
}

// Attention over the union in chunks of ACH cells (ACH / 4 pools): block (b, kv head, token group) takes chunks b,
// b + ACB, ... and keeps each of its queries' running max, sum and P V across them, written as one partial for the
// merge. A chunk's K and V rows sit in shared memory; each warp scores its queries (the kv head's AH / AKV q heads x
// the group's ATG tokens) a lane a cell.
constexpr int ACH = 32, ARS = AD + 1, ATG = 4, ACB = 80, AQW = (AH / AKV) * ATG / 8, ACP = ACH / IGROUP;
__global__ void __launch_bounds__(256)
    k_attn_part(const float* __restrict__ qg, const float* __restrict__ Kc, const float* __restrict__ Vc,
                const int* pos_dev, QsaUnion u, int T, float* __restrict__ part) {
    extern __shared__ float kv[];  // K then V, ACH rows of ARS, then each warp's query
    __shared__ int c_cell[ACH], c_pool[ACH];
    __shared__ uint32_t c_mask[ACH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* qs = kv + 2 * ACH * ARS + warp * AD;
    const int kvh = blockIdx.y, pos = *pos_dev, t0 = blockIdx.z * ATG, tn = min(T - t0, ATG);
    const int nq = (AH / AKV) * tn, n_all = pos + T, nu = union_size(u, pos, T), nch = (nu + ACP - 1) / ACP;
    const bool dense = (pos + T) / IGROUP <= TOP;
    if (tn <= 0) return;
    float m[AQW], l[AQW], o[AQW][AD / 32];
#pragma unroll
    for (int j = 0; j < AQW; ++j) {
        m[j] = -INFINITY, l[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < AD / 32; ++k) o[j][k] = 0.0f;
    }
    const float scale = rsqrtf((float)AD);
    for (int ch = blockIdx.x; ch < nch; ch += gridDim.x) {
        __syncthreads();
        {
            // the chunk's K and V rows, every load in flight at once (16 float4 a thread)
            constexpr int PER = ACH * AD / 4 / 256;
            float4 kr[PER], vr[PER];
#pragma unroll
            for (int x = 0; x < PER; ++x) {
                const int i = threadIdx.x + 256 * x, c = i / (AD / 4), d4 = i % (AD / 4), e = ch * ACP + c / IGROUP;
                const int cell = e < nu ? IGROUP * (dense ? e : u.pools[e]) + c % IGROUP : n_all;
                const bool in = cell < n_all;
                const int64_t at = ((int64_t)cell * AKV + kvh) * AD / 4 + d4;
                kr[x] = in ? reinterpret_cast<const float4*>(Kc)[at] : make_float4(0.f, 0.f, 0.f, 0.f);
                vr[x] = in ? reinterpret_cast<const float4*>(Vc)[at] : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            if (threadIdx.x < ACH) {
                const int e = ch * ACP + threadIdx.x / IGROUP, g = e >= nu ? 0 : dense ? e : u.pools[e];
                const int cell = IGROUP * g + threadIdx.x % IGROUP;
                c_cell[threadIdx.x] = e < nu && cell < n_all ? cell : -1;
                c_pool[threadIdx.x] = g;
                c_mask[threadIdx.x] = e >= nu ? 0u : dense ? 0xffffffffu : u.masks[e];
            }
#pragma unroll
            for (int x = 0; x < PER; ++x) {
                const int i = threadIdx.x + 256 * x, c = i / (AD / 4), d = 4 * (i % (AD / 4));
                float* k = kv + c * ARS + d;
                float* v = kv + (ACH + c) * ARS + d;
                k[0] = kr[x].x, k[1] = kr[x].y, k[2] = kr[x].z, k[3] = kr[x].w;
                v[0] = vr[x].x, v[1] = vr[x].y, v[2] = vr[x].z, v[3] = vr[x].w;
            }
        }
        __syncthreads();
        const int cell = c_cell[lane], pool = c_pool[lane];
        const uint32_t msk = c_mask[lane];
#pragma unroll
        for (int j = 0; j < AQW; ++j) {
            const int qi = warp + 8 * j;
            if (qi >= nq) continue;
            const int t = t0 + qi / (AH / AKV), h = kvh * (AH / AKV) + qi % (AH / AKV), p = pos + t;
            const float* q = qg + (int64_t)t * AH * 2 * AD + h * 2 * AD;
            __syncwarp();
#pragma unroll
            for (int k = 0; k < AD / 32; ++k) qs[lane + 32 * k] = q[lane + 32 * k];
            __syncwarp();
            float sc = 0.0f;
#pragma unroll 8
            for (int d = 0; d < AD; ++d) sc += qs[d] * kv[lane * ARS + d];
            const bool vis = cell >= 0 && cell <= p && ((msk >> t & 1u) || pool == (p + 1) / IGROUP);
            sc = vis ? sc * scale : -INFINITY;
            float mn = sc;
            for (int x = 16; x > 0; x >>= 1) mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, x));
            mn = fmaxf(mn, m[j]);
            if (mn == -INFINITY) continue;
            const float corr = __expf(m[j] - mn), pe = vis ? __expf(sc - mn) : 0.0f;
            l[j] = l[j] * corr + warp_sum(pe);
#pragma unroll
            for (int k = 0; k < AD / 32; ++k) o[j][k] *= corr;
            for (int c = 0; c < ACH; ++c) {
                const float pc = __shfl_sync(0xffffffffu, pe, c);
#pragma unroll
                for (int k = 0; k < AD / 32; ++k) o[j][k] = fmaf(pc, kv[(ACH + c) * ARS + lane + 32 * k], o[j][k]);
            }
            m[j] = mn;
        }
    }
#pragma unroll
    for (int j = 0; j < AQW; ++j) {
        const int qi = warp + 8 * j;
        if (qi >= nq) continue;
        const int t = t0 + qi / (AH / AKV);
        float* out =
            part + (((int64_t)blockIdx.x * AKV + kvh) * (AH / AKV) * MAXQT + (int64_t)(qi % (AH / AKV)) * MAXQT + t) *
                       (AD + 2);
        if (lane == 0) out[0] = m[j], out[1] = l[j];
#pragma unroll
        for (int k = 0; k < AD / 32; ++k) out[2 + lane + 32 * k] = o[j][k];
    }
}

// the partials of a (token, q head) merged, times the head's gate: a block per (q head, token)
__global__ void k_attn_merge(const float* __restrict__ qg, const float* __restrict__ part, const int* pos_dev,
                             QsaUnion u, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (AH / AKV), d = threadIdx.x;
    const int nb = min(ACB, (union_size(u, *pos_dev, (int)gridDim.y) + ACP - 1) / ACP);
    auto at = [&](int b) {
        return part +
               (((int64_t)b * AKV + kvh) * (AH / AKV) * MAXQT + (int64_t)(h % (AH / AKV)) * MAXQT + t) * (AD + 2);
    };
    float M = -INFINITY;
    for (int b = 0; b < nb; ++b) M = fmaxf(M, at(b)[0]);
    float L = 0.0f, o = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float* p = at(b);
        const float w = p[0] == -INFINITY ? 0.0f : __expf(p[0] - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const float g = qg[(int64_t)t * AH * 2 * AD + h * 2 * AD + AD + d];
    out[(int64_t)t * AH * AD + h * AD + d] = o / L * sigm(g);
}

template <class P>
P* zalloc(size_t n) {
    P* p;
    if (cudaMalloc(&p, n * sizeof(P)) != cudaSuccess || cudaMemset(p, 0, n * sizeof(P)) != cudaSuccess)
        throw std::runtime_error("qsa: out of device memory");
    return p;
}

template <int TT>
void score(const float* iq, const float* pooled, const int* pos, int T, QsaScratch& s, cudaStream_t st) {
    constexpr size_t smem = (TT * IH * ID + TT * BINS + 8 * SC_TILE) * sizeof(float);
    static const int grid = [] {
        int dev, sms, occ;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaFuncSetAttribute(k_qsa_score<TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_qsa_score<TT>, SC_THREADS, smem) != cudaSuccess ||
            occ < 1)
            return 0;
        return sms * occ;
    }();
    if (grid == 0) throw std::runtime_error("qsa: cannot size the score kernel");
    k_qsa_score<TT><<<grid, SC_THREADS, smem, st>>>(iq, pooled, pos, T, s.score, s.hist, s.ld);
}

}  // namespace

QsaScratch qsa_alloc(int max_cells) {
    QsaScratch s;
    s.ld = max_cells / IGROUP + 1;
    s.score = zalloc<float>((size_t)MAXQT * s.ld);
    s.hist = zalloc<uint32_t>((size_t)MAXQT * BINS);
    s.cand = zalloc<uint64_t>((size_t)MAXQT * s.ld);
    s.sel = zalloc<uint32_t>(s.ld);
    s.any = zalloc<uint32_t>(s.ld / 32 + 1);
    s.done = zalloc<uint32_t>(1);
    s.u.pools = zalloc<int32_t>(s.ld);
    s.u.masks = zalloc<uint32_t>(s.ld);
    s.u.count = zalloc<int32_t>(1);
    return s;
}

void op_qsa_select(const float* iq, const float* pooled, const int* pos, int T, QsaScratch& s, cudaStream_t st) {
    if (T < 1 || T > MAXQT) throw std::runtime_error("op_qsa_select: 1 to 16 tokens");
    if (T == 1)
        score<1>(iq, pooled, pos, T, s, st);
    else if (T <= 4)
        score<4>(iq, pooled, pos, T, s, st);
    else if (T <= 8)
        score<8>(iq, pooled, pos, T, s, st);
    else
        score<16>(iq, pooled, pos, T, s, st);
    k_qsa_select<<<T, SEL_THREADS, 0, st>>>(s.score, s.hist, s.cand, s.sel, s.any, s.done, pos, T, s.ld, s.u);
    check("select");
}

uint64_t attn_part_floats() {
    return (uint64_t)ACB * AKV * (AH / AKV) * MAXQT * (AD + 2);
}
void op_attention(const float* qg, const float* Kc, const float* Vc, const int* pos, const QsaUnion& u, int T,
                  float* part, float* out, cudaStream_t st) {
    if (T < 1 || T > MAXQT) throw std::runtime_error("op_attention: 1 to 16 tokens");
    constexpr size_t smem = (2 * ACH * ARS + 8 * AD) * sizeof(float);
    static const bool attr = [] {
        return cudaFuncSetAttribute(k_attn_part, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess;
    }();
    if (!attr) throw std::runtime_error("op_attention: cannot set the shared memory size");
    k_attn_part<<<dim3(ACB, AKV, (T + ATG - 1) / ATG), 256, smem, st>>>(qg, Kc, Vc, pos, u, T, part);
    k_attn_merge<<<dim3(AH, T), AD, 0, st>>>(qg, part, pos, u, out);
    check("attention");
}

}  // namespace q4
