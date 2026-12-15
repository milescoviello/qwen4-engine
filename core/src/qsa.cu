#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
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

// block r: the row's raw key into its session's ring, then, when it completes group g, the group's pooled key (its
// rows from the session's window where they are in it, from the ring before)
__global__ void k_pool_keys(const float* __restrict__ k, const float* __restrict__ w, QsaSessions qs,
                            const StepRows* R) {
    const int row = blockIdx.x, sl = R->rslot[row], p = R->rpos[row], pos = R->pos[sl], r0 = R->r0[sl], j = threadIdx.x;
    float* ring = qs.ring[sl];
    ring[(p % qsa::RING) * ID + j] = k[row * ID + j];
    if ((p + 1) % IGROUP != 0) return;
    const int g = p / IGROUP, pos0 = g * IGROUP;
    float m = 0.0f;
    for (int r = pos0; r < pos0 + IGROUP; ++r)
        m += r >= pos ? k[(r0 + r - pos) * ID + j] : ring[(r % qsa::RING) * ID + j];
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
    qs.pooled[sl][(int64_t)g * ID + j] = e4m3(r);
}

// Scores of session blockIdx.y's complete pools g < (pos + T) / 4 for its window's tokens, while one of them sees more
// than TOP, on the FP8 tensor cores: rows are (token, head) pairs (MT tiles of 16, zero past T), columns pools. A warp
// takes 8 pools at a time, lane l loading bytes 32 (l % 4) .. + 32 of pool l / 4's key; the K dimension is permuted the
// same way for the queries, so k-step s pairs dims 32 c + 8 s .. + 8 of both. The heads' relu'd dots are summed across
// lanes; each token's scores also land in a block histogram of their top bits, added to the global one.
constexpr int SC_THREADS = 256, SC_UN = 4;
template <int MT>
__global__ void __launch_bounds__(SC_THREADS)
    k_qsa_score(const float* __restrict__ iq, QsaSessions qs, const StepRows* R) {
    const int sl = blockIdx.y, T = R->T[sl], pos = R->pos[sl], gB = (pos + T) / IGROUP, ld = qs.sc[sl].ld;
    if (T == 0 || gB <= TOP) return;
    // only the blocks the pools need (SC_UN groups of 8 a warp), the rest gone before their setup: the grid is sized
    // for the deepest context, a step's graph for every depth
    const int ngr = (gB + 7) / 8,
              nb = min((int)gridDim.x, (ngr + SC_UN * (SC_THREADS / 32) - 1) / (SC_UN * (SC_THREADS / 32)));
    if ((int)blockIdx.x >= nb) return;
    const uint8_t* __restrict__ pooled = qs.pooled[sl];
    float* __restrict__ score = qs.sc[sl].score;
    uint32_t* __restrict__ hist = qs.sc[sl].hist;
    iq += (int64_t)R->r0[sl] * IH * ID;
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
    const int nw = nb * (SC_THREADS / 32);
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
                if (4 * mt >= T) break;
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

// Row blockIdx.y's TOP pools (token t of its session's window), once one of the session's tokens sees more than TOP,
// by gridDim.x blocks a row, each over a slice of the pools: the histogram's boundary bin, the pools above it marked
// and those in it collected as 64-bit keys (score bits, then the complement of the pool so ties go to the lower pool).
// The token's last block to finish runs radix rounds of 8 bits over the collected keys until the boundary digit's pools
// are exactly the ones still needed, and the window's last builds the union. Marks set the token's bit in sel[g] and
// the pool's bit in any. done holds the window's ticket, then per token the collected count and the ticket of its
// blocks.
__global__ void __launch_bounds__(SEL_THREADS) k_qsa_select(QsaSessions qs, const StepRows* R) {
    const int sl = R->rslot[blockIdx.y], t = (int)blockIdx.y - R->r0[sl], T = R->T[sl], pos = R->pos[sl];
    const int nb = gridDim.x, n = (pos + t + 1) / IGROUP, gB = (pos + T) / IGROUP;
    if (gB <= TOP) return;
    const QsaScratch& sc = qs.sc[sl];
    const float* __restrict__ score = sc.score;
    uint32_t* __restrict__ hist = sc.hist, * __restrict__ sel = sc.sel, * __restrict__ any = sc.any, *done = sc.done;
    uint64_t* __restrict__ cand = sc.cand;
    const int ld = sc.ld;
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
    qsa_union(sel, any, pos, T, sc.u);
    if (threadIdx.x == 0) *done = 0;
}

__device__ __forceinline__ float e4m3f(uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}
// FlashInfer's e2m1 rounding: the nearest level (0, 0.5, 1, 1.5, 2, 3, 4, 6), ties to the even one, saturating; the
// sign bit of x in bit 3
__device__ __forceinline__ uint32_t e2m1(float x) {
    const float m = fabsf(x);
    const uint32_t c = !(m > 0.25f) ? 0u
                       : m < 0.75f  ? 1u
                       : m <= 1.25f ? 2u
                       : m < 1.75f  ? 3u
                       : m <= 2.5f  ? 4u
                       : m < 3.5f   ? 5u
                       : m <= 5.0f  ? 6u
                                    : 7u;
    return (__float_as_uint(x) >> 31) << 3 | c;
}

// one thread a (K or V, token, kv head, 16 dims): FlashInfer's NVFP4 writer with global scale 1 on the bf16-rounded
// values
constexpr int KVG = AD / 16;
__global__ void k_store_kv(const float* __restrict__ k, const float* __restrict__ v, QsaSessions qs, const StepRows* R,
                           int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * T * AKV * KVG) return;
    const int s = i % KVG, h = i / KVG % AKV, t = i / KVG / AKV % T, isv = i / KVG / AKV / T;
    const float* x = (isv ? v : k) + ((int64_t)t * AKV + h) * AD + 16 * s;

    float xb[16], amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        xb[j] = __bfloat162float(__float2bfloat16_rn(x[j]));
        amax = fmaxf(amax, fabsf(xb[j]));
    }
    const uint8_t sf = e4m3(amax > 0.0f ? __fdiv_rn(amax, 6.0f) : 0.0f);
    const float sfr = e4m3f(sf), os = amax > 0.0f && sfr > 0.0f ? __fdiv_rn(1.0f, sfr) : 0.0f;
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) w[j / 8] |= e2m1(xb[j] * os) << (4 * (j % 8));
    int c, sl;
    row_of(R, t, c, sl);
    const KvCache& kv = qs.kv[sl];
    uint8_t* row = (isv ? kv.v : kv.k) + ((int64_t)(c % kv.ring) * AKV + h) * qsa::KVROW;
    *reinterpret_cast<uint2*>(row + 8 * s) = make_uint2(w[0], w[1]);
    row[AD / 2 + s] = sf;
    if (kv.hk != nullptr) {
        uint8_t* hrow = (isv ? kv.hv : kv.hk) + ((int64_t)c * AKV + h) * qsa::KVROW;
        *reinterpret_cast<uint2*>(hrow + 8 * s) = make_uint2(w[0], w[1]);
        hrow[AD / 2 + s] = sf;
    }
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
// rows of AD halves in shared memory, 16-byte chunk j of row r at chunk j ^ (r % 8): ldmatrix reads 8 rows
// conflict-free
__device__ __forceinline__ __half* swz(__half* base, int r, int j) {
    return base + r * AD + ((j ^ (r & 7)) << 3);
}

// pools in the window's union: while no token sees more than TOP it is every pool to (pos + T) / 4, left implicit
__device__ __forceinline__ int union_size(const QsaUnion& u, int pos, int T) {
    return (pos + T) / IGROUP <= TOP ? (pos + T) / IGROUP + 1 : *u.count;
}

// Attention over each session's union on the fp16 tensor cores, in chunks of ACH cells (ACP pools). Block (b, kv head,
// token group; the groups of every session in turn) holds the group's 2 MT tokens x the kv head's 8 q heads as MT row
// tiles of 16 and takes chunks b, b + ACB, ... (the same split for every step, so a row's result never depends on the
// rows beside it). A chunk's
// NVFP4 K and V rows (loaded into registers while the previous chunk computes) are dequantized into shared memory,
// exact in fp16. Warp (tile, quarter) keeps its tile's queries for its quarter of the dims in registers, split into
// fp16 high and low parts (q = hi + lo to about 22 bits); the quarters' partial scores are summed through shared
// memory, then each warp keeps the running max, sum and P V (P split the same way) of its quarter of the dims, written
// as one partial for the merge.
constexpr int ACH = 32, ACB = 40, ACP = ACH / IGROUP, AQ = 4, AUNITS = 2 * ACH * (AD / 32), SPS = ACH + 8;
template <int MT>
__global__ void __launch_bounds__(MT * AQ * 32)
    k_attn_part(const float* __restrict__ qg, QsaSessions qs, const StepRows* R, float* __restrict__ part) {
    constexpr int NT = MT * AQ * 32, TG = 16 * MT / (AH / AKV), UPT = (AUNITS + NT - 1) / NT, KS = AD / 16 / AQ;
    extern __shared__ __align__(16) __half sh[];
    __half *ks = sh, *vs = ks + ACH * AD;
    float* sp = reinterpret_cast<float*>(vs + ACH * AD);  // [MT][AQ][16][SPS] partial scores
    __shared__ int c_cell[ACH], c_pool[ACH];
    __shared__ uint32_t c_mask[ACH];
    __shared__ __half2 lut[256];  // a code byte as its two E2M1 levels
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, c4 = lane & 3;
    const int mt = warp / AQ, dq = warp % AQ;
    int z = blockIdx.z, sl = 0;
    for (; sl < MAXS; ++sl) {
        const int gs = (R->T[sl] + TG - 1) / TG;
        if (z < gs) break;
        z -= gs;
    }
    if (sl == MAXS) return;
    const KvCache kv = qs.kv[sl];
    const QsaUnion u = qs.sc[sl].u;
    // the session's window: T tokens from position pos at rows rb ..; this group's tokens t0 .. t0 + tn - 1 of it
    const int T = R->T[sl], pos = R->pos[sl], rb = R->r0[sl], kvh = blockIdx.y, t0 = z * TG, tn = min(T - t0, TG);
    const int n_all = pos + T, nu = union_size(u, pos, T), nch = (nu + ACP - 1) / ACP;
    const bool dense = (pos + T) / IGROUP <= TOP;
    // cells from here are still in the ring: a slot holds the newest cell stored in it, and a window may have stored
    // up to MAXQT cells past its end (a cut verify window), a prompt chunk all of its own
    const int in_ring = kv.hk == nullptr ? 0 : n_all + max(MAXQT, R->ahead[sl]) - kv.ring;
    for (int i = threadIdx.x; i < 256; i += NT) {
        auto level = [](uint32_t code) {
            const uint32_t lv = code & 7u;
            const float mag = lv < 4u ? 0.5f * lv : lv < 6u ? (float)lv - 2.0f : 2.0f * lv - 8.0f;
            return code & 8u ? -mag : mag;
        };
        lut[i] = __floats2half2_rn(level(i & 15u), level(i >> 4));
    }
    // a unit: 32 dims (16 code bytes, 2 scales) of one cell's K or V row
    uint4 rc[UPT];
    uint32_t rs2[UPT];
    auto load = [&](int ch) {
#pragma unroll
        for (int x = 0; x < UPT; ++x) {
            const int un = threadIdx.x + NT * x, j = un % (AD / 32), c = un / (AD / 32) % ACH,
                      isv = un / (AD / 32) / ACH;
            const int e = ch * ACP + c / IGROUP;
            const int cell = un < AUNITS && e < nu ? IGROUP * (dense ? e : u.pools[e]) + c % IGROUP : n_all;
            if (cell < n_all) {
                const bool r = cell >= in_ring;
                const uint8_t* base = isv ? (r ? kv.v : kv.hv) : (r ? kv.k : kv.hk);
                const uint8_t* row = base + ((int64_t)(r ? cell % kv.ring : cell) * AKV + kvh) * qsa::KVROW;
                rc[x] = *reinterpret_cast<const uint4*>(row + 16 * j);
                rs2[x] = *reinterpret_cast<const uint16_t*>(row + AD / 2 + 2 * j);
            } else {
                rc[x] = make_uint4(0, 0, 0, 0), rs2[x] = 0;
            }
        }
    };
    if (blockIdx.x < nch) load(blockIdx.x);
    // the A fragments of rows gid, gid + 8 for k-steps KS dq ..: tokens 2 mt and 2 mt + 1 of the group
    const int ta = t0 + 2 * mt, tb = ta + 1;
    const bool va = 2 * mt < tn, vb = 2 * mt + 1 < tn;
    uint32_t qh[KS][4], ql[KS][4];
    {
        const int hd = kvh * (AH / AKV) + gid;
        const float* qa = qg + (int64_t)(rb + ta) * AH * 2 * AD + hd * 2 * AD;
        const float* qb = qg + (int64_t)(rb + tb) * AH * 2 * AD + hd * 2 * AD;
#pragma unroll
        for (int i = 0; i < KS; ++i)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int d = 16 * (KS * dq + i) + 2 * c4 + 8 * (x >> 1);
                const float2 v = (x & 1 ? vb : va) ? *reinterpret_cast<const float2*>((x & 1 ? qb : qa) + d)
                                                   : make_float2(0.0f, 0.0f);
                const __half2 h = __floats2half2_rn(v.x, v.y);
                const float2 hf = __half22float2(h);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                qh[i][x] = *reinterpret_cast<const uint32_t*>(&h);
                ql[i][x] = *reinterpret_cast<const uint32_t*>(&lo);
            }
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const float scale = rsqrtf((float)AD);
    const int mi = lane >> 3, rr = lane & 7;
    float* spw = sp + (mt * AQ + dq) * 16 * SPS;
    for (int ch = blockIdx.x; ch < nch; ch += gridDim.x) {
        __syncthreads();
#pragma unroll
        for (int x = 0; x < UPT; ++x) {
            const int un = threadIdx.x + NT * x, j = un % (AD / 32), c = un / (AD / 32) % ACH,
                      isv = un / (AD / 32) / ACH;
            if (un >= AUNITS) break;
            const uint32_t w[4] = {rc[x].x, rc[x].y, rc[x].z, rc[x].w};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const __half2 sf = __half2half2(__nv_cvt_fp8_to_halfraw((uint8_t)(rs2[x] >> (8 * hf)), __NV_E4M3));
                __align__(16) __half2 v[8];
#pragma unroll
                for (int y = 0; y < 8; ++y) v[y] = __hmul2(lut[w[2 * hf + y / 4] >> (8 * (y % 4)) & 255u], sf);
                __half* base = isv ? vs : ks;
                *reinterpret_cast<uint4*>(swz(base, c, 4 * j + 2 * hf)) = *reinterpret_cast<const uint4*>(v);
                *reinterpret_cast<uint4*>(swz(base, c, 4 * j + 2 * hf + 1)) = *reinterpret_cast<const uint4*>(v + 4);
            }
        }
        if (threadIdx.x < ACH) {
            const int e = ch * ACP + threadIdx.x / IGROUP, g = e >= nu ? 0 : dense ? e : u.pools[e];
            const int cell = IGROUP * g + threadIdx.x % IGROUP;
            c_cell[threadIdx.x] = e < nu && cell < n_all ? cell : -1;
            c_pool[threadIdx.x] = g;
            c_mask[threadIdx.x] = e >= nu ? 0u : dense ? 0xffffffffu : u.masks[e];
        }
        if (ch + (int)gridDim.x < nch) load(ch + gridDim.x);
        __syncthreads();
        // the warp's quarter of the dims of the tile's 16 rows x the chunk's 32 cells, both query parts
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
        for (int i = 0; i < KS; ++i) {
            const int s = KS * dq + i;
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b[4];
                ldsm4(b, swz(ks, 16 * np + rr + 8 * (mi >> 1), 2 * s + (mi & 1)));
                mma_f16(sc[2 * np], qh[i], b[0], b[1]);
                mma_f16(sc[2 * np], ql[i], b[0], b[1]);
                mma_f16(sc[2 * np + 1], qh[i], b[2], b[3]);
                mma_f16(sc[2 * np + 1], ql[i], b[2], b[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<float2*>(spw + gid * SPS + 8 * j + 2 * c4) = make_float2(sc[j][0], sc[j][1]);
            *reinterpret_cast<float2*>(spw + (gid + 8) * SPS + 8 * j + 2 * c4) = make_float2(sc[j][2], sc[j][3]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
            for (int q = 0; q < AQ; ++q) {
                const float* pq = sp + (mt * AQ + q) * 16 * SPS + 8 * j + 2 * c4;
                const float2 a = *reinterpret_cast<const float2*>(pq + gid * SPS);
                const float2 b = *reinterpret_cast<const float2*>(pq + (gid + 8) * SPS);
                sc[j][0] += a.x, sc[j][1] += a.y, sc[j][2] += b.x, sc[j][3] += b.y;
            }
        }
        // visibility, the running max and sum of rows gid (x < 2) and gid + 8
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int cc = 8 * j + 2 * c4 + (x & 1), cell = c_cell[cc], t = x < 2 ? ta : tb, p = pos + t;
                const bool vis = (x < 2 ? va : vb) && cell >= 0 && cell <= p &&
                                 ((c_mask[cc] >> t & 1u) || c_pool[cc] == (p + 1) / IGROUP);
                sc[j][x] = vis ? sc[j][x] * scale : -INFINITY;
                mx[x >> 1] = fmaxf(mx[x >> 1], sc[j][x]);
            }
        float corr[2], rsum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            const float mn = fmaxf(m[r], mx[r]);
            corr[r] = mn == -INFINITY ? 1.0f : __expf(m[r] - mn);
            m[r] = mn;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const float pe = sc[j][x] == -INFINITY ? 0.0f : __expf(sc[j][x] - m[x >> 1]);
                sc[j][x] = pe;
                rsum[x >> 1] += pe;
            }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rsum[r] += __shfl_xor_sync(0xffffffffu, rsum[r], 1);
            rsum[r] += __shfl_xor_sync(0xffffffffu, rsum[r], 2);
            l[r] = l[r] * corr[r] + rsum[r];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j][0] *= corr[0], o[j][1] *= corr[0], o[j][2] *= corr[1], o[j][3] *= corr[1];
        // P V for the warp's quarter of the dims, P = hi + lo
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t ph[4], pl[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const float* sv = sc[2 * kk + (x >> 1)] + 2 * (x & 1);
                const __half2 h = __floats2half2_rn(sv[0], sv[1]);
                const float2 hf = __half22float2(h);
                const __half2 lo = __floats2half2_rn(sv[0] - hf.x, sv[1] - hf.y);
                ph[x] = *reinterpret_cast<const uint32_t*>(&h);
                pl[x] = *reinterpret_cast<const uint32_t*>(&lo);
            }
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                uint32_t b[4];
                ldsm4t(b, swz(vs, 16 * kk + rr + 8 * (mi & 1), (AD / 4 * dq + 16 * jp) / 8 + (mi >> 1)));
                mma_f16(o[2 * jp], ph, b[0], b[1]);
                mma_f16(o[2 * jp], pl, b[0], b[1]);
                mma_f16(o[2 * jp + 1], ph, b[2], b[3]);
                mma_f16(o[2 * jp + 1], pl, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = 16 * mt + gid + 8 * r, tl = row / (AH / AKV);
        if (tl >= tn) continue;
        float* out = part + (((int64_t)blockIdx.x * AKV + kvh) * (AH / AKV) * MAXQT +
                             (int64_t)(row % (AH / AKV)) * MAXQT + rb + t0 + tl) *
                                (AD + 2);
        if (dq == 0 && c4 == 0) out[0] = m[r], out[1] = l[r];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = AD / 4 * dq + 8 * j + 2 * c4;
            out[2 + d] = o[j][2 * r];
            out[3 + d] = o[j][2 * r + 1];
        }
    }
}

// a token's pools (k_attn_tok's lists): its picks and its own partial pool
constexpr int TOKL = TOP + 8;
// a staged pool (k_stage_host): its cells' K and then V rows of both kv heads
constexpr int SROW = AKV * qsa::KVROW, SPOOL = IGROUP * 2 * SROW;

// the partials of a (row, q head) merged, times the head's gate: block (q head, row), warp w takes partials w,
// w + 8, ... for 8 dims a lane, then the warps' sums are added; TOK: k_attn_tok's ns partials
template <bool TOK = false>
__global__ void __launch_bounds__(256)
    k_attn_merge(const float* __restrict__ qg, const float* __restrict__ part, QsaSessions qs, const StepRows* R,
                 float* __restrict__ out, int ns = 0) {
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (AH / AKV), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sl = R->rslot[t];
    const int nb = TOK ? ns : min(ACB, (union_size(qs.sc[sl].u, R->pos[sl], R->T[sl]) + ACP - 1) / ACP);
    auto at = [&](int b) {
        return part +
               (((int64_t)b * AKV + kvh) * (AH / AKV) * MAXQT + (int64_t)(h % (AH / AKV)) * MAXQT + t) * (AD + 2);
    };
    static_assert(AD == 8 * 32, "a lane holds 8 dims");
    __shared__ float wl[8], so[8][AD];
    float M = -INFINITY;
    for (int b = lane; b < nb; b += 32) M = fmaxf(M, at(b)[0]);
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float L = 0.0f, acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = warp; b < nb; b += 8) {
        const float* p = at(b);
        const float w = p[0] == -INFINITY ? 0.0f : __expf(p[0] - M);
        L += p[1] * w;
#pragma unroll
        for (int x = 0; x < 8; ++x) acc[x] = fmaf(p[2 + 8 * lane + x], w, acc[x]);
    }
    if (lane == 0) wl[warp] = L;
#pragma unroll
    for (int x = 0; x < 8; ++x) so[warp][8 * lane + x] = acc[x];
    __syncthreads();
    const int d = threadIdx.x;
    float Lt = 0.0f, o = 0.0f;
    for (int w = 0; w < 8; ++w) Lt += wl[w], o += so[w][d];
    const float g = qg[(int64_t)t * AH * 2 * AD + h * 2 * AD + AD + d];
    out[(int64_t)t * AH * AD + h * AD + d] = o / Lt * sigm(g);
}

// row blockIdx.x's pools in pool order: the union's entries it picked and its own partial pool (the cells k_attn_part
// lets it see), into list[row][..] and their union indices into list[MAXQT * TOKL + row * TOKL + ..]; n[row] -1 while
// the window is dense (every pool to its own, left implicit)
__global__ void __launch_bounds__(256) k_tok_list(QsaSessions qs, const StepRows* R, int* list, int* n) {
    const int row = blockIdx.x, sl = R->rslot[row], t = row - R->r0[sl], pos = R->pos[sl], T = R->T[sl];
    if ((pos + T) / IGROUP <= TOP) {
        if (threadIdx.x == 0) n[row] = -1;
        return;
    }
    const QsaUnion u = qs.sc[sl].u;
    const int nu = *u.count, own = (pos + t + 1) / IGROUP, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int wc[8], base;
    if (threadIdx.x == 0) base = 0;
    for (int i0 = 0; i0 < nu; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool keep = i < nu && ((u.masks[i] >> t & 1u) || u.pools[i] == own);
        const unsigned b = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) wc[warp] = __popc(b);
        __syncthreads();
        int at = base + __popc(b & ((1u << lane) - 1u)), total = 0;
        for (int w = 0; w < 8; ++w) at += w < warp ? wc[w] : 0, total += wc[w];
        if (keep) list[row * TOKL + at] = u.pools[i], list[(MAXQT + row) * TOKL + at] = i;
        __syncthreads();
        if (threadIdx.x == 0) base += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) n[row] = base;
}

// The window's pools with cells in host memory (below in_ring), every cell as k_attn_tok reads it, into stage at the
// session's entries (from r0 * TOKL): the union's pools cross PCIe once for all the rows that picked them. Block
// (b, slot), a warp a pool.
__global__ void __launch_bounds__(256) k_stage_host(QsaSessions qs, const StepRows* R, uint8_t* stage) {
    const int sl = blockIdx.y, T = R->T[sl], pos = R->pos[sl], n_all = pos + T;
    const KvCache kv = qs.kv[sl];
    if (T == 0 || kv.hk == nullptr) return;
    const int in_ring = n_all + max(MAXQT, R->ahead[sl]) - kv.ring;
    if (in_ring <= 0) return;
    const bool dense = (pos + T) / IGROUP <= TOP;
    const QsaUnion u = qs.sc[sl].u;
    const int nu = dense ? (pos + T) / IGROUP + 1 : *u.count, lane = threadIdx.x & 31;
    const int nw = gridDim.x * blockDim.x / 32;
    uint8_t* to = stage + (int64_t)R->r0[sl] * TOKL * SPOOL;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < nu; i += nw) {
        const int g = dense ? i : u.pools[i];
        if (IGROUP * g >= in_ring) continue;
        for (int x = lane; x < SPOOL / 16; x += 32) {
            const int c = x / (2 * SROW / 16), isv = x / (SROW / 16) % 2, o = x % (SROW / 16), cell = IGROUP * g + c;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (cell < n_all) {
                const bool r = cell >= in_ring;
                const uint8_t* base = isv ? (r ? kv.v : kv.hv) : (r ? kv.k : kv.hk);
                v = reinterpret_cast<const uint4*>(base + (int64_t)(r ? cell % kv.ring : cell) * SROW)[o];
            }
            reinterpret_cast<uint4*>(to + (int64_t)i * SPOOL)[x] = v;
        }
    }
}

// Attention of one token over its own pools (k_tok_list) on the fp16 tensor cores: block (split, kv head, row) takes
// the token's chunks of ACH cells split, split + gridDim.x, ..., so a row's result depends on its own pools alone. The
// tile's 16 rows are the kv head's 8 q heads' high parts and then their low parts (q = hi + lo, as k_attn_part), so
// one MMA gives both and a lane adds rows gid and gid + 8; P V the same way with P = hi + lo. Loading, dequantizing
// and the visibility rule as k_attn_part, cells in host memory from stage (k_stage_host); the gridDim.x partials
// (empty ones -inf) for k_attn_merge<true>.
__global__ void __launch_bounds__(AQ * 32)
    k_attn_tok(const float* __restrict__ qg, QsaSessions qs, const StepRows* R, const int* __restrict__ list,
               const int* __restrict__ nlist, const uint8_t* __restrict__ stage, float* __restrict__ part) {
    constexpr int NT = AQ * 32, UPT = (AUNITS + NT - 1) / NT, KS = AD / 16 / AQ;
    extern __shared__ __align__(16) __half sh[];
    __half *ks = sh, *vs = ks + ACH * AD;
    float* sp = reinterpret_cast<float*>(vs + ACH * AD);  // [AQ][16][SPS] partial scores
    __shared__ int c_cell[ACH];
    __shared__ __half2 lut[256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, c4 = lane & 3, dq = warp;
    const int row = blockIdx.z, kvh = blockIdx.y, sl = R->rslot[row], t = row - R->r0[sl];
    const int pos = R->pos[sl], T = R->T[sl], p = pos + t, n_all = pos + T;
    const KvCache kv = qs.kv[sl];
    const int nl = nlist[row], np = nl >= 0 ? nl : (p + 1) / IGROUP + 1, nch = (np + ACP - 1) / ACP;
    const int *pl = list + row * TOKL, *pi = list + (MAXQT + row) * TOKL;
    const uint8_t* staged = stage + (int64_t)R->r0[sl] * TOKL * SPOOL;
    const int in_ring = kv.hk == nullptr ? 0 : n_all + max(MAXQT, R->ahead[sl]) - kv.ring;
    for (int i = threadIdx.x; i < 256; i += NT) {
        auto level = [](uint32_t code) {
            const uint32_t lv = code & 7u;
            const float mag = lv < 4u ? 0.5f * lv : lv < 6u ? (float)lv - 2.0f : 2.0f * lv - 8.0f;
            return code & 8u ? -mag : mag;
        };
        lut[i] = __floats2half2_rn(level(i & 15u), level(i >> 4));
    }
    uint4 rc[UPT];
    uint32_t rs2[UPT];
    // cell c of chunk ch; its pool's list entry
    auto cell_of = [&](int c, int ch, int& e) {
        e = ch * ACP + c / IGROUP;
        return e < np ? IGROUP * (nl >= 0 ? pl[e] : e) + c % IGROUP : n_all;
    };
    auto load = [&](int ch) {
#pragma unroll
        for (int x = 0; x < UPT; ++x) {
            const int un = threadIdx.x + NT * x, j = un % (AD / 32), c = un / (AD / 32) % ACH,
                      isv = un / (AD / 32) / ACH;
            int e = 0;
            const int cell = un < AUNITS ? cell_of(c, ch, e) : n_all;
            if (cell < n_all) {
                // a cell in host memory: its pool's copy at the pool's union entry (the pool itself while dense)
                const int64_t at = nl >= 0 ? pi[e] : e;
                const uint8_t* rw = cell >= in_ring
                                        ? (isv ? kv.v : kv.k) + ((int64_t)(cell % kv.ring) * AKV + kvh) * qsa::KVROW
                                        : staged + at * SPOOL + (c % IGROUP * 2 + isv) * SROW + kvh * qsa::KVROW;
                rc[x] = *reinterpret_cast<const uint4*>(rw + 16 * j);
                rs2[x] = *reinterpret_cast<const uint16_t*>(rw + AD / 2 + 2 * j);
            } else {
                rc[x] = make_uint4(0, 0, 0, 0), rs2[x] = 0;
            }
        }
    };
    if (blockIdx.x < nch) load(blockIdx.x);
    // rows gid (high parts) and gid + 8 (low parts) of q head kvh * 8 + gid, for k-steps KS dq ..
    uint32_t qa[KS][4];
    {
        const float* q = qg + (int64_t)row * AH * 2 * AD + (kvh * (AH / AKV) + gid) * 2 * AD;
#pragma unroll
        for (int i = 0; i < KS; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int d = 16 * (KS * dq + i) + 2 * c4 + 8 * hh;
                const float2 v = *reinterpret_cast<const float2*>(q + d);
                const __half2 h = __floats2half2_rn(v.x, v.y);
                const float2 hf = __half22float2(h);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                qa[i][2 * hh] = *reinterpret_cast<const uint32_t*>(&h);
                qa[i][2 * hh + 1] = *reinterpret_cast<const uint32_t*>(&lo);
            }
    }
    float m = -INFINITY, l = 0.0f, o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const float scale = rsqrtf((float)AD);
    const int mi = lane >> 3, rr = lane & 7;
    float* spw = sp + dq * 16 * SPS;
    for (int ch = blockIdx.x; ch < nch; ch += gridDim.x) {
        __syncthreads();
#pragma unroll
        for (int x = 0; x < UPT; ++x) {
            const int un = threadIdx.x + NT * x, j = un % (AD / 32), c = un / (AD / 32) % ACH,
                      isv = un / (AD / 32) / ACH;
            if (un >= AUNITS) break;
            const uint32_t w[4] = {rc[x].x, rc[x].y, rc[x].z, rc[x].w};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const __half2 sf = __half2half2(__nv_cvt_fp8_to_halfraw((uint8_t)(rs2[x] >> (8 * hf)), __NV_E4M3));
                __align__(16) __half2 v[8];
#pragma unroll
                for (int y = 0; y < 8; ++y) v[y] = __hmul2(lut[w[2 * hf + y / 4] >> (8 * (y % 4)) & 255u], sf);
                __half* base = isv ? vs : ks;
                *reinterpret_cast<uint4*>(swz(base, c, 4 * j + 2 * hf)) = *reinterpret_cast<const uint4*>(v);
                *reinterpret_cast<uint4*>(swz(base, c, 4 * j + 2 * hf + 1)) = *reinterpret_cast<const uint4*>(v + 4);
            }
        }
        if (threadIdx.x < ACH) {
            int e;
            const int cell = cell_of(threadIdx.x, ch, e);
            c_cell[threadIdx.x] = cell < n_all ? cell : -1;
        }
        if (ch + (int)gridDim.x < nch) load(ch + gridDim.x);
        __syncthreads();
        // the warp's quarter of the dims: 16 rows (high, low parts) x the chunk's 32 cells
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
        for (int i = 0; i < KS; ++i) {
            const int s = KS * dq + i;
#pragma unroll
            for (int nq = 0; nq < 2; ++nq) {
                uint32_t b[4];
                ldsm4(b, swz(ks, 16 * nq + rr + 8 * (mi >> 1), 2 * s + (mi & 1)));
                mma_f16(sc[2 * nq], qa[i], b[0], b[1]);
                mma_f16(sc[2 * nq + 1], qa[i], b[2], b[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float2*>(spw + gid * SPS + 8 * j + 2 * c4) =
                make_float2(sc[j][0] + sc[j][2], sc[j][1] + sc[j][3]);
        __syncthreads();
        // head gid's scores of cells 8 j + 2 c4 + x, the quarters added
        float hs[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hs[j][0] = hs[j][1] = 0.0f;
#pragma unroll
            for (int q = 0; q < AQ; ++q) {
                const float2 a = *reinterpret_cast<const float2*>(sp + (q * 16 + gid) * SPS + 8 * j + 2 * c4);
                hs[j][0] += a.x, hs[j][1] += a.y;
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const int cell = c_cell[8 * j + 2 * c4 + x];
                hs[j][x] = cell >= 0 && cell <= p ? hs[j][x] * scale : -INFINITY;
                mx = fmaxf(mx, hs[j][x]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m, mx), corr = mn == -INFINITY ? 1.0f : __expf(m - mn);
        m = mn;
        float rsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                hs[j][x] = hs[j][x] == -INFINITY ? 0.0f : __expf(hs[j][x] - m);
                rsum += hs[j][x];
            }
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
        l = l * corr + rsum;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j][0] *= corr, o[j][1] *= corr, o[j][2] *= corr, o[j][3] *= corr;
        // P V for the warp's quarter of the dims: A rows gid = P's high parts, gid + 8 its low parts
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa[4];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const float* sv = hs[2 * kk + hh];
                const __half2 h = __floats2half2_rn(sv[0], sv[1]);
                const float2 hf = __half22float2(h);
                const __half2 lo = __floats2half2_rn(sv[0] - hf.x, sv[1] - hf.y);
                pa[2 * hh] = *reinterpret_cast<const uint32_t*>(&h);
                pa[2 * hh + 1] = *reinterpret_cast<const uint32_t*>(&lo);
            }
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                uint32_t b[4];
                ldsm4t(b, swz(vs, 16 * kk + rr + 8 * (mi & 1), (AD / 4 * dq + 16 * jp) / 8 + (mi >> 1)));
                mma_f16(o[2 * jp], pa, b[0], b[1]);
                mma_f16(o[2 * jp + 1], pa, b[2], b[3]);
            }
        }
    }
    float* out =
        part + (((int64_t)blockIdx.x * AKV + kvh) * (AH / AKV) * MAXQT + (int64_t)gid * MAXQT + row) * (AD + 2);
    if (dq == 0 && c4 == 0) out[0] = m, out[1] = l;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = AD / 4 * dq + 8 * j + 2 * c4;
        out[2 + d] = o[j][0] + o[j][2];
        out[3 + d] = o[j][1] + o[j][3];
    }
}

template <class P>
P* zalloc(size_t n) {
    P* p;
    if (cudaMalloc(&p, n * sizeof(P)) != cudaSuccess || cudaMemset(p, 0, n * sizeof(P)) != cudaSuccess)
        throw std::runtime_error("qsa: out of device memory");
    return p;
}

int sm_count() {
    static const int n = [] {
        int dev, c = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 0;
        return c;
    }();
    if (n == 0) throw std::runtime_error("qsa: no device");
    return n;
}

template <int MT>
void score(const float* iq, const QsaSessions& qs, const StepRows* rows, int slots, cudaStream_t st) {
    static const int occ = [] {
        int o = 0;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k_qsa_score<MT>, SC_THREADS, 0) == cudaSuccess ? o : 0;
    }();
    if (occ < 1) throw std::runtime_error("qsa: cannot size the score kernel");
    k_qsa_score<MT><<<dim3(std::max(1, sm_count() * occ / slots), slots), SC_THREADS, 0, st>>>(iq, qs, rows);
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

void op_pool_keys(const float* k, const float* w, const QsaSessions& qs, const StepRows* rows, int T, cudaStream_t st) {
    k_pool_keys<<<T, ID, 0, st>>>(k, w, qs, rows);
    check("pool_keys");
}

void op_qsa_select(const float* iq, const QsaSessions& qs, const StepRows* rows, int T, int slots, cudaStream_t st) {
    if (T < 1 || T > MAXQT || slots < 1 || slots > MAXS) throw std::runtime_error("op_qsa_select: 1 to 16 rows");
    if (T <= 4)
        score<1>(iq, qs, rows, slots, st);
    else if (T <= 8)
        score<2>(iq, qs, rows, slots, st);
    else if (T <= 12)
        score<3>(iq, qs, rows, slots, st);
    else
        score<4>(iq, qs, rows, slots, st);
    k_qsa_select<<<dim3(std::max(1, 2 * sm_count() / T), T), SEL_THREADS, 0, st>>>(qs, rows);
    check("select");
}

uint64_t attn_part_floats() {
    return (uint64_t)ACB * AKV * (AH / AKV) * MAXQT * (AD + 2);
}
void op_store_kv(const float* k, const float* v, const QsaSessions& qs, const StepRows* rows, int T, cudaStream_t st) {
    k_store_kv<<<(2 * T * AKV * KVG + 127) / 128, 128, 0, st>>>(k, v, qs, rows, T);
    check("store_kv");
}

template <int MT>
void attention(const float* qg, const QsaSessions& qs, const StepRows* rows, int T, int slots, float* part,
               cudaStream_t st) {
    constexpr size_t smem = 2 * ACH * AD * sizeof(__half) + MT * AQ * 16 * SPS * sizeof(float);
    static const bool attr =
        cudaFuncSetAttribute(k_attn_part<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess;
    if (!attr) throw std::runtime_error("op_attention: cannot set the shared memory size");
    // the sessions' groups of TG tokens: at most this many, however the rows split
    constexpr int TG = 16 * MT / (AH / AKV);
    const int nz = (T + TG - 1) / TG + slots - 1;
    k_attn_part<MT><<<dim3(ACB, AKV, nz), MT * AQ * 32, smem, st>>>(qg, qs, rows, part);
}
void op_attention(const float* qg, const QsaSessions& qs, const StepRows* rows, int T, int slots, float* part,
                  float* out, cudaStream_t st) {
    if (T < 1 || T > MAXQT || slots < 1 || slots > MAXS) throw std::runtime_error("op_attention: 1 to 16 rows");
    if (T <= 2)
        attention<1>(qg, qs, rows, T, slots, part, st);
    else if (T <= 4)
        attention<2>(qg, qs, rows, T, slots, part, st);
    else if (T <= 6)
        attention<3>(qg, qs, rows, T, slots, part, st);
    else
        attention<4>(qg, qs, rows, T, slots, part, st);
    k_attn_merge<<<dim3(AH, T), 256, 0, st>>>(qg, part, qs, rows, out);
    check("attention");
}

uint64_t attn_tok_ints() {
    return (uint64_t)MAXQT * (2 * TOKL + 1);
}
uint64_t attn_tok_stage_bytes() {
    return (uint64_t)MAXQT * TOKL * SPOOL;
}
void op_attention_tok(const float* qg, const QsaSessions& qs, const StepRows* rows, int T, int slots, float* part,
                      int* lists, uint8_t* stage, float* out, cudaStream_t st) {
    if (T < 1 || T > MAXQT || slots < 1 || slots > MAXS) throw std::runtime_error("op_attention: 1 to 16 rows");
    constexpr size_t smem = 2 * ACH * AD * sizeof(__half) + AQ * 16 * SPS * sizeof(float);
    // the same split for a row whatever the window (Q4_ATTN_SPLIT to try others)
    static const int ns = [] {
        const char* v = std::getenv("Q4_ATTN_SPLIT");
        return v ? std::max(1, std::min(ACB, std::atoi(v))) : 16;
    }();
    k_tok_list<<<T, 256, 0, st>>>(qs, rows, lists, lists + 2 * MAXQT * TOKL);
    // only sessions with cells in host memory have anything to copy
    bool host = false;
    for (int s = 0; s < MAXS; ++s) host = host || qs.kv[s].hk != nullptr;
    if (host) k_stage_host<<<dim3(16, MAXS), 256, 0, st>>>(qs, rows, stage);
    k_attn_tok<<<dim3(ns, AKV, T), AQ * 32, smem, st>>>(qg, qs, rows, lists, lists + 2 * MAXQT * TOKL, stage, part);
    k_attn_merge<true><<<dim3(AH, T), 256, 0, st>>>(qg, part, qs, rows, out, ns);
    check("attention");
}

}  // namespace q4
