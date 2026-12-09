#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mma.cuh"
#include "ops.cuh"
#include "qsa.cuh"

namespace q4 {
namespace {

using namespace geo;
using qsa::BINS;
using qsa::TOP;
constexpr float EPS = 1e-6f;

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

constexpr int SEL_THREADS = 512;

__device__ float block_sum(float v) {
    __shared__ float sw[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sw[w] = v;
    __syncthreads();
    v = (int)threadIdx.x < (int)((blockDim.x + 31) >> 5) ? sw[threadIdx.x] : 0.0f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sw[0] = v;
    __syncthreads();
    const float r = sw[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ uint8_t e4m3(float x) {
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

// block t: the window token's raw key into the ring, then, when it completes group g, the group's pooled key (its
// rows from the window where they are in it, from the ring before)
__global__ void k_pool_keys(const float* __restrict__ k, float* __restrict__ ring, const float* __restrict__ w,
                            const int* pos_dev, uint8_t* __restrict__ pooled) {
    const int pos = *pos_dev, p = pos + (int)blockIdx.x, j = threadIdx.x;
    ring[(p % qsa::RING) * ID + j] = k[blockIdx.x * ID + j];
    if ((p + 1) % IGROUP != 0) return;
    const int g = p / IGROUP, pos0 = g * IGROUP;
    float m = 0.0f;
    for (int r = pos0; r < pos0 + IGROUP; ++r) m += r >= pos ? k[(r - pos) * ID + j] : ring[(r % qsa::RING) * ID + j];
    m *= 1.0f / IGROUP;
    __shared__ float v[ID];
    v[j] = m * rsqrtf(block_sum(m * m) / ID + EPS) * w[j];
    __syncthreads();
    float r = v[j];
    if (j < NROT) {
        const int i = j % (NROT / 2);
        const float a = (float)pos0 * powf(1.0e7f, -2.0f * (float)i / (float)NROT);
        const float c = cosf(a), s = sinf(a);
        r = j < NROT / 2 ? v[j] * c - v[j + NROT / 2] * s : v[j] * c + v[j - NROT / 2] * s;
    }
    pooled[(int64_t)g * ID + j] = e4m3(r);
}

// Scores of the complete pools g < (pos + T) / 4 for the window's tokens, while some token sees more than TOP, on the
// FP8 tensor cores: rows are (token, head) pairs (MT tiles of 16, zero past T), columns pools. A warp takes 8 pools at
// a time, lane l loading bytes 32 (l % 4) .. + 32 of pool l / 4's key; the K dimension is permuted the same way for
// the queries, so k-step s pairs dims 32 c + 8 s .. + 8 of both. The heads' relu'd dots are summed across lanes; each
// token's scores also land in a block histogram of their top bits, added to the global one.
constexpr int SC_THREADS = 256, SC_UN = 4;
template <int MT>
__global__ void __launch_bounds__(SC_THREADS)
    k_qsa_score(const float* __restrict__ iq, const uint8_t* __restrict__ pooled, const int* pos_dev, int T,
                float* __restrict__ score, uint32_t* __restrict__ hist, int ld) {
    const int pos = *pos_dev, gB = (pos + T) / IGROUP;
    if (gB <= TOP) return;
    __shared__ uint32_t h[MT * 4 * BINS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, c = lane & 3;
    for (int i = threadIdx.x; i < MT * 4 * BINS; i += SC_THREADS) h[i] = 0;
    uint32_t qa[MT][2][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int R = 16 * mt + gid + 8 * hf, t = R / IH, hh = R % IH;
            const float* q = iq + ((int64_t)t * IH + hh) * ID + 32 * c;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t wd = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) wd |= (uint32_t)(t < T ? e4m3(q[4 * i + b]) : 0) << (8 * b);
                qa[mt][hf][i] = wd;
            }
        }
    __syncthreads();
    const float scale = rsqrtf((float)ID);
    const int ngr = (gB + 7) / 8, nw = gridDim.x * (SC_THREADS / 32);
    for (int gr0 = blockIdx.x * (SC_THREADS / 32) + warp; gr0 < ngr; gr0 += SC_UN * nw) {
        uint4 kv[SC_UN][2];
#pragma unroll
        for (int u = 0; u < SC_UN; ++u) {
            const int gn = (gr0 + u * nw) * 8 + gid;
            const uint4* src = reinterpret_cast<const uint4*>(pooled + (int64_t)gn * ID + 32 * c);
            const bool in = gr0 + u * nw < ngr && gn < gB;
            kv[u][0] = in ? src[0] : make_uint4(0, 0, 0, 0);
            kv[u][1] = in ? src[1] : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < SC_UN; ++u) {
            const int gr = gr0 + u * nw;
            if (gr >= ngr) break;
            const uint32_t kw[8] = {kv[u][0].x, kv[u][0].y, kv[u][0].z, kv[u][0].w,
                                    kv[u][1].x, kv[u][1].y, kv[u][1].z, kv[u][1].w};
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const uint32_t a[4] = {qa[mt][0][2 * st], qa[mt][1][2 * st], qa[mt][0][2 * st + 1],
                                           qa[mt][1][2 * st + 1]};
                    mma_e4m3(acc, a, kw[2 * st], kw[2 * st + 1]);
                }
                // rows gid (c0, c1) and gid + 8 (c2, c3): token 4 mt + row / 4, head row % 4 (lane bits 2..3)
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    float v = fmaxf(acc[x], 0.0f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    const int t = 4 * mt + (gid + 8 * (x >> 1)) / IH, g = gr * 8 + 2 * c + (x & 1);
                    if (gid % IH == 0 && t < T && g < (pos + t + 1) / IGROUP) {
                        const float sv = v * scale;
                        score[(int64_t)t * ld + g] = sv;
                        atomicAdd(&h[t * BINS + (__float_as_uint(sv) >> 22)], 1u);
                    }
                }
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

// Token blockIdx.y's TOP pools, once some window token sees more than TOP, by gridDim.x blocks a token, each over a
// slice of the pools: the histogram's boundary bin, the pools above it marked and those in it collected as 64-bit keys
// (score bits, then the complement of the pool so ties go to the lower pool). The token's last block to finish runs
// radix rounds of 8 bits over the collected keys until the boundary digit's pools are exactly the ones still needed,
// and the window's last builds the union. Marks set the token's bit in sel[g] and the pool's bit in any. done holds
// the window's ticket, then per token the collected count and the ticket of its blocks.
__global__ void __launch_bounds__(SEL_THREADS)
    k_qsa_select(const float* __restrict__ score, uint32_t* __restrict__ hist, uint64_t* __restrict__ cand,
                 uint32_t* __restrict__ sel, uint32_t* __restrict__ any, uint32_t* done, const int* pos_dev, int T,
                 int ld, QsaUnion u) {
    const int t = blockIdx.y, nb = gridDim.x, pos = *pos_dev, n = (pos + t + 1) / IGROUP, gB = (pos + T) / IGROUP;
    if (gB <= TOP) return;
    const int g0 = (int)((int64_t)n * blockIdx.x / nb), g1 = (int)((int64_t)n * (blockIdx.x + 1) / nb);
    const uint32_t bit = 1u << t;
    auto mark = [&](int g) {
        atomicOr(&sel[g], bit);
        atomicOr(&any[g >> 5], 1u << (g & 31));
    };
    uint32_t *hr = hist + (int64_t)t * BINS, *ncand = done + 1 + t, *ticket = done + 1 + MAXQT + t;
    uint64_t* cr = cand + (int64_t)t * ld;
    __shared__ uint32_t cnt[256];
    __shared__ uint32_t s_dig, s_need, s_cnt;
    __shared__ bool s_last;
    uint32_t total;
    const int lane = threadIdx.x & 31;
    if (n <= TOP) {
        for (int g = g0 + threadIdx.x; g < g1; g += SEL_THREADS) mark(g);
    } else {
        const int b = BINS - 1 - (int)threadIdx.x;
        const uint32_t c = b >= 0 ? hr[b] : 0;
        const uint32_t cum = scan_incl(c, total);
        if (b >= 0 && cum >= TOP && cum - c < TOP) s_dig = b, s_need = TOP - (cum - c);
        __syncthreads();
        const uint32_t b1 = s_dig;
        const float* sr = score + (int64_t)t * ld;
        for (int g = g0 + (int)threadIdx.x; g - (int)threadIdx.x < g1; g += SEL_THREADS) {
            const uint32_t v = g < g1 ? __float_as_uint(sr[g]) : 0u, d = v >> 22;
            const bool in = g < g1 && d == b1;
            if (g < g1 && d > b1) mark(g);
            const uint32_t ballot = __ballot_sync(0xffffffffu, in);
            uint32_t base = 0;
            if (lane == 0 && ballot != 0) base = atomicAdd(ncand, __popc(ballot));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (in) cr[base + __popc(ballot & ((1u << lane) - 1))] = (uint64_t)v << 32 | (0xffffffffu - (uint32_t)g);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(ticket, 1u) == (uint32_t)nb - 1;
    }
    __syncthreads();
    if (!s_last) return;
    if (n > TOP) {
        const int m = (int)__ldcg(ncand);
        uint32_t need = s_need;
        uint64_t prefix = s_dig;
        for (int lo = 54; need > 0;) {
            const int sh = lo > 8 ? lo - 8 : 0;
            const uint64_t dm = (1ull << (lo - sh)) - 1;
            if (threadIdx.x < 256) cnt[threadIdx.x] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < m; i += SEL_THREADS) {
                const uint64_t k = __ldcg(cr + i);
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
                const uint64_t k = __ldcg(cr + i);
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
    for (int b = threadIdx.x; b < BINS; b += SEL_THREADS) hr[b] = 0;
    if (threadIdx.x == 0) *ncand = 0, *ticket = 0;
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

template <int MT>
void score(const float* iq, const uint8_t* pooled, const int* pos, int T, QsaScratch& s, cudaStream_t st) {
    static const int grid = [] {
        int dev, sms, occ;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_qsa_score<MT>, SC_THREADS, 0) != cudaSuccess ||
            occ < 1)
            return 0;
        return sms * occ;
    }();
    if (grid == 0) throw std::runtime_error("qsa: cannot size the score kernel");
    k_qsa_score<MT><<<grid, SC_THREADS, 0, st>>>(iq, pooled, pos, T, s.score, s.hist, s.ld);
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
    s.done = zalloc<uint32_t>(1 + 2 * MAXQT);
    s.u.pools = zalloc<int32_t>(s.ld);
    s.u.masks = zalloc<uint32_t>(s.ld);
    s.u.count = zalloc<int32_t>(1);
    return s;
}

void op_pool_keys(const float* k, float* ring, const float* w, const int* pos, int T, uint8_t* pooled,
                  cudaStream_t st) {
    k_pool_keys<<<T, ID, 0, st>>>(k, ring, w, pos, pooled);
    check("pool_keys");
}

void op_qsa_select(const float* iq, const uint8_t* pooled, const int* pos, int T, QsaScratch& s, cudaStream_t st) {
    if (T < 1 || T > MAXQT) throw std::runtime_error("op_qsa_select: 1 to 16 tokens");
    if (T <= 4)
        score<1>(iq, pooled, pos, T, s, st);
    else if (T <= 8)
        score<2>(iq, pooled, pos, T, s, st);
    else if (T <= 12)
        score<3>(iq, pooled, pos, T, s, st);
    else
        score<4>(iq, pooled, pos, T, s, st);
    static const int sms = [] {
        int dev, n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 0;
        return n;
    }();
    if (sms == 0) throw std::runtime_error("qsa: no device");
    const int per = std::max(1, 2 * sms / T);
    k_qsa_select<<<dim3(per, T), SEL_THREADS, 0, st>>>(s.score, s.hist, s.cand, s.sel, s.any, s.done, pos, T, s.ld,
                                                       s.u);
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
