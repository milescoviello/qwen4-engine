#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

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
    // the window's query rows (token, head) in e4m3, 4 to a word: read once by the block, coalesced, each value
    // converted once (rows padded to 36 words so a fragment's 16-byte reads of 8 rows fall in different banks)
    __shared__ __align__(16) uint32_t qw[MT * 16][36];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, c = lane & 3;
    for (int i = threadIdx.x; i < MT * 4 * BINS; i += SC_THREADS) h[i] = 0;
    for (int i = threadIdx.x; i < MT * 16 * (ID / 4); i += SC_THREADS) {
        const int r = i / (ID / 4), w = i % (ID / 4);
        uint32_t wd = 0;
        if (r / IH < T) {
            const float4 v = *reinterpret_cast<const float4*>(iq + (int64_t)r * ID + 4 * w);
            wd = (uint32_t)e4m3(v.x) | (uint32_t)e4m3(v.y) << 8 | (uint32_t)e4m3(v.z) << 16 | (uint32_t)e4m3(v.w) << 24;
        }
        qw[r][w] = wd;
    }
    __syncthreads();
    uint32_t qa[MT][2][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const uint32_t* row = qw[16 * mt + gid + 8 * hf] + 8 * c;
            const uint4 a = *reinterpret_cast<const uint4*>(row), b = *reinterpret_cast<const uint4*>(row + 4);
            qa[mt][hf][0] = a.x, qa[mt][hf][1] = a.y, qa[mt][hf][2] = a.z, qa[mt][hf][3] = a.w;
            qa[mt][hf][4] = b.x, qa[mt][hf][5] = b.y, qa[mt][hf][6] = b.z, qa[mt][hf][7] = b.w;
        }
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

// the stage: a session's union entry e at entry r0 * TOP + session + e (its rows' picks, at most TOP a row, and one
// more for a short context's own pools); an entry is a pool's K cells then its V cells, AKV heads each
constexpr int SPOOL = 2 * IGROUP * AKV * qsa::KVROW, SENTRIES = MAXQT * TOP + MAXS;
__device__ __forceinline__ const uint8_t* staged(const QsaSessions& qs, const StepRows* R, int sl, int e, int isv,
                                                 int c, int kvh) {
    return qs.stage + (int64_t)(R->r0[sl] * TOP + sl + e) * SPOOL + ((isv * IGROUP + c) * AKV + kvh) * qsa::KVROW;
}
// the first cell a window ending at n_all reads from the ring (older ones only the host copy holds); 0 without one
__device__ __forceinline__ int ring_from(const KvCache& kv, const StepRows* R, int sl, int n_all) {
    return kv.hk == nullptr ? 0 : n_all + max(MAXQT, R->ahead[sl]) - kv.ring;
}

// each session's union pools with cells only the host copy holds, copied to the stage at their union entries: a warp
// a pool (blockIdx.y: the session), many in flight, so PCIe runs near its bandwidth (the attention reads them in
// chunk-sized bites, a few at a time)
__global__ void __launch_bounds__(256) k_stage(QsaSessions qs, const StepRows* R) {
    const int sl = blockIdx.y, T = R->T[sl];
    const KvCache kv = qs.kv[sl];
    if (T == 0 || kv.hk == nullptr) return;
    const int pos = R->pos[sl], n_all = pos + T, nu = union_size(qs.sc[sl].u, pos, T);
    const bool dense = n_all / IGROUP <= TOP;
    const int from = ring_from(kv, R, sl, n_all), lane = threadIdx.x & 31;
    constexpr int W = IGROUP * AKV * qsa::KVROW / 16;  // uint4 of a pool's K (or V)
    for (int e = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; e < nu; e += (gridDim.x * blockDim.x) >> 5) {
        const int g = dense ? e : qs.sc[sl].u.pools[e];
        if (IGROUP * g >= from) continue;
        const int64_t src = (int64_t)IGROUP * g * AKV * qsa::KVROW;
        uint4* dst = reinterpret_cast<uint4*>(qs.stage + (int64_t)(R->r0[sl] * TOP + sl + e) * SPOOL);
        const int slot = g & (qs.cpools - 1);
        if (qs.cpools > 0 && qs.ctag[sl][slot] == g) {
            const uint4* c = reinterpret_cast<const uint4*>(qs.cache[sl] + (int64_t)slot * SPOOL);
            for (int j = lane; j < 2 * W; j += 32) dst[j] = c[j];
            continue;
        }
        for (int j = lane; j < 2 * W; j += 32)
            dst[j] = reinterpret_cast<const uint4*>((j < W ? kv.hk : kv.hv) + src)[j % W];
        if (qs.cpools > 0 && lane == 0) atomicMax(qs.cwin[sl] + slot, g);
    }
}

// after k_stage: each cache slot claimed this step takes its winner (the largest pool id that came from the host for
// it) from the stage, so two pools of one slot never mix; the claims go back to -1
__global__ void __launch_bounds__(256) k_stage_keep(QsaSessions qs, const StepRows* R) {
    const int sl = blockIdx.y, T = R->T[sl];
    const KvCache kv = qs.kv[sl];
    if (T == 0 || kv.hk == nullptr || qs.cpools == 0) return;
    const int pos = R->pos[sl], n_all = pos + T, nu = union_size(qs.sc[sl].u, pos, T);
    const bool dense = n_all / IGROUP <= TOP;
    const int from = ring_from(kv, R, sl, n_all), lane = threadIdx.x & 31;
    constexpr int W = IGROUP * AKV * qsa::KVROW / 16;
    for (int e = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; e < nu; e += (gridDim.x * blockDim.x) >> 5) {
        const int g = dense ? e : qs.sc[sl].u.pools[e];
        const int slot = g & (qs.cpools - 1);
        if (IGROUP * g >= from || qs.cwin[sl][slot] != g) continue;
        const uint4* src = reinterpret_cast<const uint4*>(qs.stage + (int64_t)(R->r0[sl] * TOP + sl + e) * SPOOL);
        uint4* c = reinterpret_cast<uint4*>(qs.cache[sl] + (int64_t)slot * SPOOL);
        for (int j = lane; j < 2 * W; j += 32) c[j] = src[j];
        __syncwarp();
        if (lane == 0) qs.ctag[sl][slot] = g, qs.cwin[sl][slot] = -1;
    }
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
    const int in_ring = ring_from(kv, R, sl, n_all);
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
                // the ring's newest cells, the rest from the stage (k_stage copied every pool with an older cell)
                const uint8_t* row = cell >= in_ring
                                         ? (isv ? kv.v : kv.k) + ((int64_t)(cell % kv.ring) * AKV + kvh) * qsa::KVROW
                                         : staged(qs, R, sl, e, isv, c % IGROUP, kvh);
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

// each window row's picks among its session's union in union order, its own partial pool last (k_attn_tok's lists):
// block (row) of LW warps, warp w over a contiguous share of the entries, 32 at a time
constexpr int LW = 8;
__global__ void __launch_bounds__(LW * 32) k_qsa_lists(QsaSessions qs, const StepRows* R) {
    const int row = blockIdx.y, sl = R->rslot[row], t = row - R->r0[sl], p = R->rpos[row];
    const int T = R->T[sl], pos = R->pos[sl], own = (p + 1) / IGROUP;
    if ((pos + T) / IGROUP <= TOP) return;  // dense: k_attn_tok takes pool r directly
    const QsaUnion u = qs.sc[sl].u;
    const int gA = (pos + 1) / IGROUP, gB = (pos + T) / IGROUP, ne = *u.count - (gB - gA) + own - gA;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = (ne + LW - 1) / LW;
    const int e0 = min(warp * per, ne), e1 = min(e0 + per, ne);
    auto picked = [&](int e) { return e < e1 && (e == ne - 1 || (__ldg(u.masks + e) >> t & 1u)); };
    __shared__ int wc[LW];
    int c = 0;
    for (int e = e0; e < e1; e += 32) c += __popc(__ballot_sync(0xffffffffu, picked(e + lane)));
    if (lane == 0) wc[warp] = c;
    __syncthreads();
    int at = 0, n = 0;
    for (int w = 0; w < LW; ++w) at += w < warp ? wc[w] : 0, n += wc[w];
    int32_t* out = u.lists + (int64_t)t * (TOP + 1);
    for (int e = e0; e < e1; e += 32) {
        const bool pk = picked(e + lane);
        const uint32_t b = __ballot_sync(0xffffffffu, pk);
        if (pk) out[at + __popc(b & ((1u << lane) - 1))] = e + lane;
        at += __popc(b);
    }
    if (threadIdx.x == 0) u.lcount[t] = n;
}

// A prompt chunk's attention, each window row over its own pools, on the fp16 tensor cores. A row's pools are the union
// entries it picked, and its own partial pool (p + 1) / 4 (in a short context every pool to there); block (slice, row)
// takes the row's pools of rank [SP slice, SP (slice + 1)), so what a row computes depends on its own pools alone,
// never on the rows beside it, and no row computes on the other rows' cells (a window's rows pick nearly disjoint pools
// deep in a context: its union is up to 16 times a row's). Warp (kv head, quarter) takes 8 of them, 16 cells at a time:
// the NVFP4 K rows dequantized into its shared memory (exact in fp16), scores of the kv head's 8 q heads (fp16, rows
// 0-7 of a 16-row tile) against them, the running max and sum, then V the same way and P V (P in fp16). The kv head's 4
// warps are combined into one partial per (slice, row, q head) for the merge. Rounding-level against the exact path.
constexpr int SP = 32, NSL = (TOP + 1 + SP - 1) / SP, AWQ = 4, ACC = 16;  // ACC: cells a warp's step
constexpr int AT_THREADS = AKV * AWQ * 32;
constexpr size_t AT_SMEM = (size_t)AKV * AWQ * ACC * AD * sizeof(__half);  // a warp's K or V of a step
static_assert(SP == AWQ * 8 && 8 * IGROUP == 2 * ACC, "a warp: 8 pools, two steps of 16 cells");
static_assert(AT_SMEM >= (size_t)AKV * AWQ * 8 * AD * sizeof(float) / 2, "the combine fits");
__global__ void __launch_bounds__(AT_THREADS)
    k_attn_tok(const float* __restrict__ qg, QsaSessions qs, const StepRows* R, float* __restrict__ part) {
    extern __shared__ __align__(16) __half sh[];
    __shared__ int list[SP], s_cnt;  // the slice's union entries (dense: pools)
    __shared__ __half2 lut[256];     // a code byte as its two E2M1 levels
    __shared__ float wm[AKV * AWQ][8], wl[AKV * AWQ][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, c4 = lane & 3;
    const int kvh = warp / AWQ, wq = warp % AWQ, mi = lane >> 3, rr = lane & 7;
    const int row = blockIdx.y, slice = blockIdx.x, sl = R->rslot[row], t = row - R->r0[sl], p = R->rpos[row];
    const KvCache kv = qs.kv[sl];
    const QsaUnion u = qs.sc[sl].u;
    const int T = R->T[sl], pos = R->pos[sl], n_all = pos + T, own = (p + 1) / IGROUP;
    const bool dense = (pos + T) / IGROUP <= TOP;
    // cells from here are still in the ring: a slot holds the newest cell stored in it, and a window may have stored
    // up to MAXQT cells past its end (a cut verify window), a prompt chunk all of its own
    const int in_ring = ring_from(kv, R, sl, n_all);
    for (int i = threadIdx.x; i < 256; i += AT_THREADS) {
        auto level = [](uint32_t code) {
            const uint32_t lv = code & 7u;
            const float mag = lv < 4u ? 0.5f * lv : lv < 6u ? (float)lv - 2.0f : 2.0f * lv - 8.0f;
            return code & 8u ? -mag : mag;
        };
        lut[i] = __floats2half2_rn(level(i & 15u), level(i >> 4));
    }
    // the slice's pools: rank r of the row's list. Dense, pool r; else k_qsa_lists' entries of the row: the union
    // entries to the own pool's (the window's pools follow the picked ones, from gA on) that it picked, and the own
    // pool
    {
        const int r0 = SP * slice;
        if (dense) {
            if (threadIdx.x < SP) list[threadIdx.x] = r0 + (int)threadIdx.x;
            if (threadIdx.x == 0) s_cnt = own + 1;
        } else {
            if (threadIdx.x < SP && r0 + (int)threadIdx.x <= TOP)
                list[threadIdx.x] = __ldg(u.lists + (int64_t)t * (TOP + 1) + r0 + threadIdx.x);
            if (threadIdx.x == 0) s_cnt = __ldg(u.lcount + t);
        }
    }
    __syncthreads();
    const int np = max(0, min(SP, s_cnt - SP * slice));  // the slice's pools
    auto pool = [&](int e) { return dense ? e : __ldg(u.pools + e); };
    // the kv head's 8 q heads as the tile's rows: A fragments of k-step s, rows 0-7 hi, 8-15 lo
    uint32_t qa[AD / 16][4];
    {
        const float* q = qg + (int64_t)row * AH * 2 * AD + (kvh * (AH / AKV) + gid) * 2 * AD;
#pragma unroll
        for (int s = 0; s < AD / 16; ++s)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const float2 v = *reinterpret_cast<const float2*>(q + 16 * s + 8 * x + 2 * c4);
                const __half2 h = __floats2half2_rn(v.x, v.y);
                qa[s][2 * x] = *reinterpret_cast<const uint32_t*>(&h);
                qa[s][2 * x + 1] = 0u;
            }
    }
    __half* buf = sh + (size_t)warp * ACC * AD;
    const float scale = rsqrtf((float)AD);
    float m = -INFINITY, l = 0.0f, o[AD / 8][2];
#pragma unroll
    for (int j = 0; j < AD / 8; ++j) o[j][0] = o[j][1] = 0.0f;
    // a step's 16 cells (pools 8 wq + 4 st .. + 4 of the slice) dequantized from K (isv 0) or V into buf: a lane takes
    // units of 32 dims (16 code bytes, 2 scales)
    auto fill = [&](int st, int isv) {
#pragma unroll
        for (int x = 0; x < ACC * (AD / 32) / 32; ++x) {
            const int un = lane + 32 * x, j = un % (AD / 32), c = un / (AD / 32), k = 8 * wq + 4 * st + c / IGROUP;
            const int e = k < np ? list[k] : 0, cell = k < np ? IGROUP * pool(e) + c % IGROUP : n_all;
            uint4 rc = make_uint4(0, 0, 0, 0);
            uint32_t rs2 = 0;
            if (cell <= p) {
                // the ring's newest cells, the rest from the stage (k_stage copied every pool with an older cell)
                const uint8_t* rw = cell >= in_ring
                                        ? (isv ? kv.v : kv.k) + ((int64_t)(cell % kv.ring) * AKV + kvh) * qsa::KVROW
                                        : staged(qs, R, sl, e, isv, c % IGROUP, kvh);
                rc = *reinterpret_cast<const uint4*>(rw + 16 * j);
                rs2 = *reinterpret_cast<const uint16_t*>(rw + AD / 2 + 2 * j);
            }
            const uint32_t w[4] = {rc.x, rc.y, rc.z, rc.w};
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const __half2 sf = __half2half2(__nv_cvt_fp8_to_halfraw((uint8_t)(rs2 >> (8 * hf)), __NV_E4M3));
                __align__(16) __half2 v[8];
#pragma unroll
                for (int y = 0; y < 8; ++y) v[y] = __hmul2(lut[w[2 * hf + y / 4] >> (8 * (y % 4)) & 255u], sf);
                *reinterpret_cast<uint4*>(swz(buf, c, 4 * j + 2 * hf)) = *reinterpret_cast<const uint4*>(v);
                *reinterpret_cast<uint4*>(swz(buf, c, 4 * j + 2 * hf + 1)) = *reinterpret_cast<const uint4*>(v + 4);
            }
        }
        __syncwarp();
    };
    for (int st = 0; st < 2 && 8 * wq + 4 * st < np; ++st) {
        fill(st, 0);
        // scores: 2 n-tiles of 8 cells, both query parts in the tile's rows
        float sc[2][4] = {};
#pragma unroll
        for (int s = 0; s < AD / 16; ++s) {
            uint32_t b[4];
            ldsm4(b, swz(buf, rr + 8 * (mi >> 1), 2 * s + (mi & 1)));
            mma_f16(sc[0], qa[s], b[0], b[1]);
            mma_f16(sc[1], qa[s], b[2], b[3]);
        }
        __syncwarp();
        // head gid's scores of cells 8 n + 2 c4 + i (rows gid and gid + 8 added), visibility, running max and sum
        float v[2][2], mx = -INFINITY;
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int c = 8 * n + 2 * c4 + i, k = 8 * wq + 4 * st + c / IGROUP;
                const bool vis = k < np && IGROUP * pool(list[k]) + c % IGROUP <= p;
                v[n][i] = vis ? (sc[n][i] + sc[n][2 + i]) * scale : -INFINITY;
                mx = fmaxf(mx, v[n][i]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m, mx), corr = mn == -INFINITY ? 1.0f : __expf(m - mn);
        m = mn;
        float rs = 0.0f;
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                v[n][i] = v[n][i] == -INFINITY ? 0.0f : __expf(v[n][i] - m);
                rs += v[n][i];
            }
        rs += __shfl_xor_sync(0xffffffffu, rs, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        l = l * corr + rs;
#pragma unroll
        for (int j = 0; j < AD / 8; ++j) o[j][0] *= corr, o[j][1] *= corr;
        // P as the A fragment (rows 0-7; 8-15 zero), then P V over the 256 dims
        uint32_t pa[4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const __half2 h = __floats2half2_rn(v[n][0], v[n][1]);
            pa[2 * n] = *reinterpret_cast<const uint32_t*>(&h);
            pa[2 * n + 1] = 0u;
        }
        fill(st, 1);
#pragma unroll
        for (int jp = 0; jp < AD / 16; ++jp) {
            uint32_t b[4];
            ldsm4t(b, swz(buf, rr + 8 * (mi & 1), 2 * jp + (mi >> 1)));
            float t0[4] = {}, t1[4] = {};
            mma_f16(t0, pa, b[0], b[1]);
            mma_f16(t1, pa, b[2], b[3]);
            o[2 * jp][0] += t0[0] + t0[2], o[2 * jp][1] += t0[1] + t0[3];
            o[2 * jp + 1][0] += t1[0] + t1[2], o[2 * jp + 1][1] += t1[1] + t1[3];
        }
        __syncwarp();
    }
    // the kv head's 4 warps into one partial per q head, in warp order
    if (c4 == 0) wm[warp][gid] = m, wl[warp][gid] = l;
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < AWQ; ++w) M = fmaxf(M, wm[kvh * AWQ + w][gid]);
    const float f = m == -INFINITY ? 0.0f : __expf(m - M);
    float* so = reinterpret_cast<float*>(sh) + (size_t)warp * 8 * AD / 2;  // [8 heads][AD / 2]: this warp's dims half
    __syncthreads();
    for (int hfd = 0; hfd < 2; ++hfd) {
        // half hfd of the dims: each warp's scaled O into its own slot, then warp wq sums its quarter of the heads x
        // dims
#pragma unroll
        for (int j = 0; j < AD / 16; ++j) {
            const int jj = hfd * (AD / 16) + j;
            so[gid * (AD / 2) + 8 * j + 2 * c4] = o[jj][0] * f;
            so[gid * (AD / 2) + 8 * j + 2 * c4 + 1] = o[jj][1] * f;
        }
        __syncthreads();
        for (int i = lane; i < 2 * (AD / 2); i += 32) {
            const int hd = 2 * wq + i / (AD / 2), d = i % (AD / 2);
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < AWQ; ++w)
                acc += reinterpret_cast<const float*>(sh)[(size_t)(kvh * AWQ + w) * 8 * AD / 2 + hd * (AD / 2) + d];
            float* out =
                part + (((int64_t)slice * AKV + kvh) * (AH / AKV) * MAXQT + (int64_t)hd * MAXQT + row) * (AD + 2);
            out[2 + hfd * (AD / 2) + d] = acc;
            if (hfd == 0 && d == 0) {
                // head hd's max over its warps, and its sum at that max
                float Mh = -INFINITY, L = 0.0f;
#pragma unroll
                for (int w = 0; w < AWQ; ++w) Mh = fmaxf(Mh, wm[kvh * AWQ + w][hd]);
#pragma unroll
                for (int w = 0; w < AWQ; ++w) {
                    const float mw = wm[kvh * AWQ + w][hd];
                    L += mw == -INFINITY ? 0.0f : wl[kvh * AWQ + w][hd] * __expf(mw - Mh);
                }
                out[0] = Mh, out[1] = L;
            }
        }
        __syncthreads();
    }
}

// the partials of a (row, q head) merged, times the head's gate: block (q head, row), warp w takes partials w,
// w + 8, ... for 8 dims a lane, then the warps' sums are added
template <bool TOK>
__global__ void __launch_bounds__(256) k_attn_merge(const float* __restrict__ qg, const float* __restrict__ part,
                                                    QsaSessions qs, const StepRows* R, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (AH / AKV), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sl = R->rslot[t];
    const int nb = TOK ? NSL : min(ACB, (union_size(qs.sc[sl].u, R->pos[sl], R->T[sl]) + ACP - 1) / ACP);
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

namespace {
// the scratch's arrays for caches of up to max_cells cells, each from 256 bytes on; with `at`, placed there
size_t qsa_lay(int max_cells, uint8_t* at, QsaScratch* s) {
    const size_t ld = max_cells / IGROUP + 1;
    size_t off = 0;
    auto take = [&](auto*& p, size_t n) {
        if (at != nullptr) p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(at + off);
        off += (n * sizeof(*p) + 255) / 256 * 256;
    };
    QsaScratch t;
    QsaScratch& x = s != nullptr ? *s : t;
    x.ld = (int)ld;
    take(x.score, MAXQT * ld);
    take(x.hist, (size_t)MAXQT * BINS);
    take(x.cand, MAXQT * ld);
    take(x.sel, ld);
    take(x.any, ld / 32 + 1);
    take(x.done, 1 + 2 * MAXQT);
    take(x.u.pools, ld);
    take(x.u.masks, ld);
    take(x.u.count, 1);
    take(x.u.lists, (size_t)MAXQT * (TOP + 1));
    take(x.u.lcount, MAXQT);
    return off;
}
}  // namespace

size_t qsa_scratch_bytes(int max_cells) {
    return qsa_lay(max_cells, nullptr, nullptr);
}
QsaScratch qsa_place(int max_cells, uint8_t* at) {
    QsaScratch s;
    qsa_lay(max_cells, at, &s);
    return s;
}
QsaScratch qsa_alloc(int max_cells) {
    return qsa_place(max_cells, zalloc<uint8_t>(qsa_scratch_bytes(max_cells)));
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
    return (uint64_t)std::max(NSL, ACB) * AKV * (AH / AKV) * MAXQT * (AD + 2);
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
uint64_t stage_bytes() {
    return (uint64_t)SENTRIES * SPOOL;
}
uint64_t stage_cache_bytes(int pools) {
    const auto up = [](uint64_t b) { return (b + 255) / 256 * 256; };
    return up((uint64_t)pools * SPOOL) + 2 * up((uint64_t)pools * 4);
}
void stage_cache_clear(const QsaSessions& qs, int sl, cudaStream_t st) {
    if (qs.cpools == 0 || qs.ctag[sl] == nullptr) return;
    if (cudaMemsetAsync(qs.ctag[sl], 0xFF, (size_t)qs.cpools * 4, st) != cudaSuccess ||
        cudaMemsetAsync(qs.cwin[sl], 0xFF, (size_t)qs.cpools * 4, st) != cudaSuccess)
        throw std::runtime_error("stage_cache_clear: memset");
}
void op_attention(const float* qg, const QsaSessions& qs, const StepRows* rows, int T, int slots, int tile_rows,
                  float* part, float* out, cudaStream_t st, bool exact) {
    if (T < 1 || T > MAXQT || slots < 1 || slots > MAXS) throw std::runtime_error("op_attention: 1 to 16 rows");
    if (qs.stage == nullptr) throw std::runtime_error("op_attention: no stage");
    k_stage<<<dim3(SENTRIES / 8 / MAXS + 1, slots), 256, 0, st>>>(qs, rows);
    if (qs.cpools > 0) k_stage_keep<<<dim3(SENTRIES / 8 / MAXS + 1, slots), 256, 0, st>>>(qs, rows);
    if (!exact) {
        static const bool attr =
            cudaFuncSetAttribute(k_attn_tok, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)AT_SMEM) == cudaSuccess;
        if (!attr) throw std::runtime_error("op_attention: cannot set the shared memory size");
        k_qsa_lists<<<dim3(1, T), LW * 32, 0, st>>>(qs, rows);
        k_attn_tok<<<dim3(NSL, T), AT_THREADS, AT_SMEM, st>>>(qg, qs, rows, part);
        k_attn_merge<true><<<dim3(AH, T), 256, 0, st>>>(qg, part, qs, rows, out);
        check("attention");
        return;
    }
    // the tiles sized for tile_rows, about the rows a session has: a group holds one session's tokens and nz groups
    // cover any split, so four sessions of a few rows each fill small blocks (two a multiprocessor) instead of a
    // quarter of big ones
    const int per = tile_rows;
    if (per <= 2)
        attention<1>(qg, qs, rows, T, slots, part, st);
    else if (per <= 4)
        attention<2>(qg, qs, rows, T, slots, part, st);
    else if (per <= 6)
        attention<3>(qg, qs, rows, T, slots, part, st);
    else
        attention<4>(qg, qs, rows, T, slots, part, st);
    k_attn_merge<false><<<dim3(AH, T), 256, 0, st>>>(qg, part, qs, rows, out);
    check("attention");
}

}  // namespace q4
