#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "df2.hpp"
#include "df2pack.hpp"
#include "mmv.cuh"
#include "mq6.cuh"
#include "quant.cuh"

namespace q4 {
namespace {

// the pack's geometry (checked against its cfg at load)
constexpr int N = 2048, L = 5, NH = 16, NKV = 2, HD = 128, FF = 6144, WIN = 2048, NG = N / 16, CS = 4 * NG;
constexpr int RANK = 256, TOPK = 16, TOPP = 32, NTAP = 5, RING = 4096, QKV = (NH + 2 * NKV) * HD;
constexpr int B = Drafter::kBlock, ND = Drafter::kDrafts, MAXR = Drafter::kMaxRows, MAXS = Drafter::kMaxSessions;
constexpr int BR = MAXS * B;  // rows of a draft of every session's block
// A draft's groups in device memory, 4 ints a group (one session's block of B rows): [0] the session, [1] the anchor,
// [2] the anchor's position
struct Rings {
    const float *k[MAXS], *v[MAXS];
};
constexpr float EPS = 1e-6f;
constexpr double THETA = 1e7;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("drafter ") + what + ": " + cudaGetErrorString(e));
}
void check(const char* what) {
    ck(cudaGetLastError(), what);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float s[32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) s[w] = v;
    __syncthreads();
    v = lane < (int)(blockDim.x >> 5) ? s[lane] : 0.0f;
    return warp_sum(v);
}
// each block's tokens: its group's anchor, then mask tokens
__global__ void k_embed(const uint8_t* E, int type, uint64_t rb, const int* bm, int mask, float* h) {
    const int r = blockIdx.x;
    const uint8_t* row = E + (uint64_t)(r % B == 0 ? bm[4 * (r / B) + 1] : mask) * rb;
    for (int i = threadIdx.x; i < N; i += blockDim.x) h[(int64_t)r * N + i] = q4_elem(type, row, i);
}

// y = x rsqrt(mean x^2 + eps) w, a block per row
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const float* xr = x + (int64_t)blockIdx.x * N;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / N + EPS);
    for (int i = threadIdx.x; i < N; i += blockDim.x) y[(int64_t)blockIdx.x * N + i] = xr[i] * r * w[i];
}

// The grouped dynamic 2-tap convolution over each block's rows: out[b][c] = resid[b][c] + sum over o in {0, 1} with
// row b - o in the same block of (base[o][c] + dyn[b][o][c / 16]) x[b - o][c]; dyn rows of CS, this convolution's half
// at dyn_off.
__global__ void k_conv(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_off,
                       const float* __restrict__ base, const float* resid, float* out) {
    const int b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o)
        if (b % B - o >= 0)
            acc = fmaf(base[o * N + c] + dyn[(int64_t)b * CS + dyn_off + o * NG + c / 16], x[(int64_t)(b - o) * N + c],
                       acc);
    out[(int64_t)b * N + c] = resid != nullptr ? resid[(int64_t)b * N + c] + acc : acc;
}

__constant__ double c_inv_freq[HD / 2];  // THETA^(-2i / HD)

// RMS norm over one head of 128 with gamma, then NeoX rope over all 128 dims at position pos (angle in double, reduced
// to [-pi, pi]); in place on x. A block of 128 per (row, head).
__device__ void norm_rope(float* x, const float* g, int pos) {
    __shared__ float y[HD];
    const int d = threadIdx.x;
    const float v = x[d];
    const float r = rsqrtf(block_sum(v * v) / HD + EPS);
    y[d] = v * r * g[d];
    __syncthreads();
    const int i = d & 63;
    double ang = (double)pos * c_inv_freq[i];
    ang -= 6.283185307179586 * rint(ang / 6.283185307179586);
    float s, c;
    sincosf((float)ang, &s, &c);
    x[d] = d < 64 ? y[d] * c - y[d + 64] * s : y[d] * c + y[d - 64] * s;
}

// each block's q and k heads (rows of QKV: q heads, k heads, v heads), at positions s + row of the block
__global__ void k_qk(float* qkv, const float* qn, const float* kn, const int* bm) {
    const int r = blockIdx.x, h = blockIdx.y;
    float* x = qkv + (int64_t)r * QKV + h * HD;
    norm_rope(x, h < NH ? qn : kn, bm[4 * (r / B) + 2] + r % B);
}

// context rows: k (normed, roped) and v into the ring slot of each row's position; kv rows of [k heads | v heads]
__global__ void k_ring(float* kv, const float* kn, const int* meta, float* rk, float* rv) {
    const int r = blockIdx.x, h = blockIdx.y, p = meta[2] + r;
    float* k = kv + (int64_t)r * 2 * NKV * HD + h * HD;
    norm_rope(k, kn, p);
    const int slot = p & (RING - 1);
    rk[((int64_t)h * RING + slot) * HD + threadIdx.x] = k[threadIdx.x];
    rv[((int64_t)h * RING + slot) * HD + threadIdx.x] = kv[(int64_t)r * 2 * NKV * HD + (NKV + h) * HD + threadIdx.x];
}

// Attention of each block's rows over the context rows of the window before the block in its session's ring (row r at
// position s + r sees positions in (s + r - WIN, s)) and all of the block's rows, in chunks of ACH keys of the list
// [context from s - WIN + 1, then the block]. Grid block (chunk, kv head, ARG rows) holds the chunk's K and V in shared
// memory and scores the NH / NKV q heads x ARG rows that read that kv head, a warp a query, a lane a key; the merge
// combines the chunks.
constexpr int ACH = 32, ARS = HD + 1, AMAXCH = (WIN - 1 + B + ACH - 1) / ACH, ARG = 2;  // ARG rows a block
__global__ void __launch_bounds__(256)
    k_attn_part(const float* __restrict__ qkv, Rings rings, const int* bm, float* __restrict__ part) {
    __shared__ float kvs[2 * ACH * ARS], qs[8][HD];
    const int g = blockIdx.z * ARG / B, gb = g * B, s = bm[4 * g + 2];
    const float* __restrict__ rk = rings.k[bm[4 * g]], * __restrict__ rv = rings.v[bm[4 * g]];
    const int ch = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int lo = max(0, s - WIN + 1), nctx = s - lo, nk = nctx + B, k0 = ch * ACH;
    if (k0 >= nk) return;
    {
        // the chunk's K and V rows as float4, all of a thread's loads issued before the stores
        constexpr int PER = ACH * HD / 4 / 256;
        float4 kr[PER], vr[PER];
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int i = threadIdx.x + 256 * u, c = i / (HD / 4), d4 = i % (HD / 4), k = k0 + c;
            const float4* ks =
                reinterpret_cast<const float4*>(k < nctx ? rk + ((int64_t)kvh * RING + ((lo + k) & (RING - 1))) * HD
                                                         : qkv + (int64_t)(gb + k - nctx) * QKV + (NH + kvh) * HD);
            const float4* vs = reinterpret_cast<const float4*>(
                k < nctx ? rv + ((int64_t)kvh * RING + ((lo + k) & (RING - 1))) * HD
                         : qkv + (int64_t)(gb + k - nctx) * QKV + (NH + NKV + kvh) * HD);
            const bool in = k < nk;
            kr[u] = in ? ks[d4] : make_float4(0.f, 0.f, 0.f, 0.f);
            vr[u] = in ? vs[d4] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int i = threadIdx.x + 256 * u, c = i / (HD / 4), d = 4 * (i % (HD / 4));
            float* kd = kvs + c * ARS + d;
            float* vd = kvs + (ACH + c) * ARS + d;
            kd[0] = kr[u].x, kd[1] = kr[u].y, kd[2] = kr[u].z, kd[3] = kr[u].w;
            vd[0] = vr[u].x, vd[1] = vr[u].y, vd[2] = vr[u].z, vd[3] = vr[u].w;
        }
    }
    __syncthreads();
    for (int qi = w; qi < (NH / NKV) * ARG; qi += 8) {
        const int r = blockIdx.z * ARG + qi / (NH / NKV), h = kvh * (NH / NKV) + qi % (NH / NKV), k = k0 + lane;
        __syncwarp();
        for (int d = lane; d < HD; d += 32) qs[w][d] = qkv[(int64_t)r * QKV + h * HD + d] * rsqrtf((float)HD);
        __syncwarp();
        float sc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < HD; ++d) sc += qs[w][d] * kvs[lane * ARS + d];
        const bool vis = k < nk && (k >= nctx || lo + k > s + r % B - WIN);
        sc = vis ? sc : -INFINITY;
        float m = sc;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float pk = vis ? __expf(sc - m) : 0.0f;
        const float l = warp_sum(pk);
        float o4[HD / 32] = {};
        for (int c = 0; c < ACH; ++c) {
            const float pc = __shfl_sync(0xffffffffu, pk, c);
#pragma unroll
            for (int j = 0; j < HD / 32; ++j) o4[j] = fmaf(pc, kvs[(ACH + c) * ARS + lane + 32 * j], o4[j]);
        }
        float* out = part + (((int64_t)ch * NH + h) * BR + r) * (HD + 2);
        if (lane == 0) {
            out[0] = m;
            out[1] = l;
        }
#pragma unroll
        for (int j = 0; j < HD / 32; ++j) out[2 + lane + 32 * j] = o4[j];
    }
}

__global__ void k_attn_merge(const float* __restrict__ part, const int* bm, float* __restrict__ out) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x, s = bm[4 * (r / B) + 2];
    const int nk = s - max(0, s - WIN + 1) + B, nch = (nk + ACH - 1) / ACH;
    auto at = [&](int ch) { return part + (((int64_t)ch * NH + h) * BR + r) * (HD + 2); };
    float M = -INFINITY;
    for (int ch = 0; ch < nch; ++ch) M = fmaxf(M, at(ch)[0]);
    float L = 0.0f, o = 0.0f;
    for (int ch = 0; ch < nch; ++ch) {
        const float* p = at(ch);
        const float wgt = p[0] == -INFINITY ? 0.0f : __expf(p[0] - M);
        L += p[1] * wgt;
        o = fmaf(p[2 + d], wgt, o);
    }
    out[(int64_t)r * NH * HD + h * HD + d] = o / L;
}

// The 16 largest of n values (ties to the lower index) of block (row, part): values v + (row * parts + part) * n with
// indices idx (null: part * n + i); out[(row * parts + part)][16], indices mapped through map when given.
__global__ void __launch_bounds__(256)
    k_top16(const float* __restrict__ v, const int32_t* __restrict__ idx, int n, const int32_t* __restrict__ map,
            float* __restrict__ ov, int32_t* __restrict__ oi) {
    __shared__ float cv[256 * TOPK];
    __shared__ int ci[256 * TOPK];
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int64_t blk = (int64_t)blockIdx.x * gridDim.y + blockIdx.y;
    const int t = threadIdx.x;
    v += blk * n;
    if (idx != nullptr) idx += blk * n;
    float lv[TOPK];
    int li[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0x7fffffff;
    }
    for (int i = t; i < n; i += 256) {
        float x = v[i];
        int ix = idx != nullptr ? idx[i] : (int)blockIdx.y * n + i;
        if (x < lv[TOPK - 1] || (x == lv[TOPK - 1] && ix > li[TOPK - 1])) continue;
#pragma unroll
        for (int j = 0; j < TOPK; ++j)
            if (x > lv[j] || (x == lv[j] && ix < li[j])) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = x;
                li[j] = ix;
                x = tv;
                ix = ti;
            }
    }
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        cv[t * TOPK + j] = lv[j];
        ci[t * TOPK + j] = li[j];
    }
    __syncthreads();
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = t; i < 256 * TOPK; i += 256)
            if (cv[i] > bv || (cv[i] == bv && ci[i] < bi)) {
                bv = cv[i];
                bi = ci[i];
                bp = i;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float xv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int xi = __shfl_xor_sync(0xffffffffu, bi, o), xp = __shfl_xor_sync(0xffffffffu, bp, o);
            if (xv > bv || (xv == bv && xi < bi)) {
                bv = xv;
                bi = xi;
                bp = xp;
            }
        }
        if ((t & 31) == 0) {
            wv[t >> 5] = bv;
            wi[t >> 5] = bp;
        }
        __syncthreads();
        if (t == 0) {
            int best = 0;
            for (int w = 1; w < 8; ++w)
                if (wv[w] > wv[best] || (wv[w] == wv[best] && ci[wi[w]] < ci[wi[best]])) best = w;
            const int at = wi[best];
            ov[blk * TOPK + k] = cv[at];
            oi[blk * TOPK + k] = map != nullptr ? map[ci[at]] : ci[at];
            cv[at] = -INFINITY;
            ci[at] = 0x7fffffff;
        }
        __syncthreads();
    }
}

// The selector's greedy walk over block blockIdx.x's draft rows (rows 1 .. ND of it): draft row i scores each of its 16
// candidates as its logit plus succ[cand] . (pred[prev] * hp[i]), takes the best (and its softmax probability over the
// 16) and moves on; the session's ND drafts and probabilities.
__global__ void __launch_bounds__(256)
    k_select(const float* __restrict__ hp, const float* __restrict__ val, const int32_t* __restrict__ tok,
             const __nv_bfloat16* __restrict__ pred, const __nv_bfloat16* __restrict__ succ, const int* bm,
             int32_t* drafts, float* probs) {
    __shared__ float vp[RANK], sc[TOPK];
    __shared__ int prev;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, g = blockIdx.x;
    hp += (int64_t)(g * B + 1) * RANK;
    val += (int64_t)(g * B + 1) * TOPK;
    tok += (int64_t)(g * B + 1) * TOPK;
    drafts += ND * bm[4 * g];
    probs += ND * bm[4 * g];
    if (t == 0) prev = bm[4 * g + 1];
    __syncthreads();
    for (int i = 0; i < ND; ++i) {
        vp[t] = __bfloat162float(pred[(int64_t)prev * RANK + t]) * hp[i * RANK + t];
        __syncthreads();
        for (int j = 2 * w; j < 2 * w + 2; ++j) {
            const __nv_bfloat16* sr = succ + (int64_t)tok[i * TOPK + j] * RANK;
            float a = 0.0f;
            for (int e = lane; e < RANK; e += 32) a = fmaf(__bfloat162float(sr[e]), vp[e], a);
            a = warp_sum(a);
            if (lane == 0) sc[j] = val[i * TOPK + j] + a;
        }
        __syncthreads();
        if (t == 0) {
            int bj = 0;
            for (int j = 1; j < TOPK; ++j)
                if (sc[j] > sc[bj]) bj = j;
            float z = 0.0f;
            for (int j = 0; j < TOPK; ++j) z += __expf(sc[j] - sc[bj]);
            drafts[i] = tok[i * TOPK + bj];
            probs[i] = 1.0f / z;
            prev = drafts[i];
        }
        __syncthreads();
    }
}

}  // namespace

struct Drafter::Impl {
    Df2Pack pack;
    std::vector<int> taps;
    int mask = 0, nvocab = 0;
    const uint8_t* embd;
    int embd_type;
    uint64_t embd_rb;
    struct Layer {
        uint8_t *akp, *mkp, *qkv, *o, *gu, *down;
        float *in_ln, *post_ln, *qn, *kn, *abase, *mbase;
        float *rk[MAXS], *rv[MAXS];  // each session's K/V ring
    };
    Layer Ls[L];
    uint8_t *fc, *hp, *head;
    float *hidden_norm, *norm;
    __nv_bfloat16 *pred, *succ;
    int32_t* vocab;
    QAct qt, qa, qb;  // qb: rows MAXR .. of a draft of more than two blocks
    float *fcy, *cxn, *kvy, *h, *xn, *dyn, *xc, *qkvy, *att, *o, *gu, *mlp, *fn, *logits, *partv, *topv, *hsel, *probs,
        *apart;
    int32_t *parti, *topt, *drafts;  // drafts and probs: ND per session
    // each session's round scalars on the device (4 a session: [0] anchor, [1] its position, [2] the first context
    // row's position), staged through pinned memory; the drafter's own stream and, per session, the graphs of a draft
    // and of a context update of n rows
    // and a draft's groups (bm, 4 ints a group), likewise
    int sessions = 1;
    int32_t *meta = nullptr, *h_meta = nullptr, *h_out = nullptr;  // h_out: drafts then probs (as int32 bits)
    int32_t *bm = nullptr, *h_bm = nullptr;
    cudaStream_t ds = nullptr;
    cudaEvent_t in = nullptr, out = nullptr, staged = nullptr;
    cudaGraphExec_t draft_graph[MAXS + 1] = {}, ctx_graph[MAXS][MAXR + 1] = {};
    float* ctx_in = nullptr;  // the context rows' taps, copied in for the graph

    void record_context(int n, int sl);
    void record_draft(int G);
    // y[r][o] = W[o] . x[r] for the R rows of x quantized by quant (in halves of MAXR rows)
    void quant(const float* x, int R, int K, bool swiglu = false);
    void mm(const uint8_t* W, int rows, int K, int R, float* y);
    // runs `g` on the drafter's stream after the caller's stream reaches here, with session sl's meta from h_meta (and
    // n rows of taps copied in first when given), or with the draft groups when sl < 0; then the caller's stream waits
    // for it
    void run(cudaGraphExec_t g, cudaStream_t st, int sl, const float* taps = nullptr, int n = 0);

    std::vector<void*> owned;  // every device allocation, freed with the drafter

    explicit Impl(const std::string& path) : pack(path) {}
    ~Impl() {
        for (auto& gs : ctx_graph)
            for (auto g : gs)
                if (g != nullptr) cudaGraphExecDestroy(g);
        for (auto g : draft_graph)
            if (g != nullptr) cudaGraphExecDestroy(g);
        for (cudaEvent_t e : {in, out, staged})
            if (e != nullptr) cudaEventDestroy(e);
        if (ds != nullptr) cudaStreamDestroy(ds);
        if (h_meta != nullptr) cudaFreeHost(h_meta);
        if (h_bm != nullptr) cudaFreeHost(h_bm);
        if (h_out != nullptr) cudaFreeHost(h_out);
        for (void* p : owned) cudaFree(p);
    }
    template <class P>
    P* dalloc(size_t n) {
        P* p = nullptr;
        ck(cudaMalloc(&p, n * sizeof(P)), "alloc");
        owned.push_back(p);
        return p;
    }

    float* f32(const std::string& name, int64_t elems) {
        const Df2Tensor& t = pack.need(name);
        if (t.dtype != "f32" || t.rows * t.cols != elems) throw std::runtime_error("drafter: unexpected " + name);
        float* d = dalloc<float>(elems);
        ck(cudaMemcpy(d, pack.data(t), t.bytes, cudaMemcpyHostToDevice), name.c_str());
        return d;
    }
    // Q8_0 matrices stacked by rows (the same K), tiled for mmv_q8
    uint8_t* q8(const std::vector<std::string>& names, int K) {
        std::vector<uint8_t> raw;
        int64_t rows = 0;
        for (const auto& name : names) {
            const Df2Tensor& t = pack.need(name);
            if (t.dtype != "q8_0" || t.cols != K) throw std::runtime_error("drafter: unexpected " + name);
            raw.insert(raw.end(), pack.data(t), pack.data(t) + t.bytes);
            rows += t.rows;
        }
        uint8_t* r = nullptr;
        ck(cudaMalloc(&r, raw.size()), "upload");
        uint8_t* w = dalloc<uint8_t>(tiled_q8_bytes(rows, K));
        ck(cudaMemcpy(r, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload");
        tile_q8(r, rows, K, w, nullptr);
        ck(cudaDeviceSynchronize(), "tile");
        cudaFree(r);
        return w;
    }
};

Drafter::Drafter(const std::string& path, const DrafterTarget& tg, int sessions) : p_(new Impl(path)) {
    if (sessions < 1 || sessions > MAXS) throw std::runtime_error("drafter: 1 to 4 sessions");
    p_->sessions = sessions;
    Impl& I = *p_;
    const Df2Pack& pk = I.pack;
    if (pk.cfg_int("hidden") != N || pk.cfg_int("layers") != L || pk.cfg_int("heads") != NH ||
        pk.cfg_int("kv_heads") != NKV || pk.cfg_int("head_dim") != HD || pk.cfg_int("inter") != FF ||
        pk.cfg_int("window") != WIN || pk.cfg_int("block") != B || pk.cfg_int("conv_group") != N / NG ||
        pk.cfg_int("conv_kernel") != 2 || pk.cfg_int("rank") != RANK || pk.cfg_int("top_k") != TOPK ||
        pk.cfg_float("rope_theta") != THETA || std::fabs(pk.cfg_float("eps") - EPS) > 1e-12)
        throw std::runtime_error("drafter: the pack's geometry is not the one this drafter is built for");
    {
        double inv[HD / 2];
        for (int i = 0; i < HD / 2; ++i) inv[i] = std::pow(THETA, -2.0 * i / HD);
        ck(cudaMemcpyToSymbol(c_inv_freq, inv, sizeof(inv)), "rope table");
    }
    I.taps = pk.cfg_ints("taps");
    if ((int)I.taps.size() != NTAP) throw std::runtime_error("drafter: expected 5 taps");
    I.mask = pk.cfg_int("mask_token");
    I.embd = tg.embd;
    I.embd_type = tg.embd_type;
    I.embd_rb = tg.embd_row_bytes;
    I.fc = I.q8({"fc.weight"}, NTAP * N);
    I.hidden_norm = I.f32("hidden_norm.weight", N);
    I.norm = I.f32("norm.weight", N);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::Layer& y = I.Ls[l];
        y.akp = I.q8({p + "attention_conv.kernel_projection.weight"}, N);
        y.mkp = I.q8({p + "mlp_conv.kernel_projection.weight"}, N);
        y.qkv = I.q8({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, N);
        y.o = I.q8({p + "self_attn.o_proj.weight"}, NH * HD);
        y.gu = I.q8({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, N);
        y.down = I.q8({p + "mlp.down_proj.weight"}, FF);
        y.in_ln = I.f32(p + "input_layernorm.weight", N);
        y.post_ln = I.f32(p + "post_attention_layernorm.weight", N);
        y.qn = I.f32(p + "self_attn.q_norm.weight", HD);
        y.kn = I.f32(p + "self_attn.k_norm.weight", HD);
        y.abase = I.f32(p + "attention_conv.base_kernel", 4 * N);
        y.mbase = I.f32(p + "mlp_conv.base_kernel", 4 * N);
        for (int sl = 0; sl < sessions; ++sl) {
            y.rk[sl] = I.dalloc<float>((size_t)NKV * RING * HD);
            y.rv[sl] = I.dalloc<float>((size_t)NKV * RING * HD);
            ck(cudaMemset(y.rk[sl], 0, (size_t)NKV * RING * HD * 4), "ring");
            ck(cudaMemset(y.rv[sl], 0, (size_t)NKV * RING * HD * 4), "ring");
        }
    }
    I.hp = I.q8({"candidate_selector.hidden_projection.weight"}, N);
    for (auto [dst, name] :
         {std::pair<__nv_bfloat16**, const char*>{&I.pred, "candidate_selector.predecessor_codebook"},
          {&I.succ, "candidate_selector.successor_codebook"}}) {
        const Df2Tensor& t = pk.need(name);
        if (t.dtype != "bf16" || t.cols != RANK) throw std::runtime_error(std::string("drafter: unexpected ") + name);
        *dst = I.dalloc<__nv_bfloat16>((size_t)t.rows * RANK);
        ck(cudaMemcpy(*dst, pk.data(t), t.bytes, cudaMemcpyHostToDevice), name);
    }
    // the head rows of the draft vocabulary, gathered from the target's GGUF and tiled
    {
        std::FILE* vf = std::fopen(tg.vocab_file.c_str(), "rb");
        if (vf == nullptr) throw std::runtime_error("drafter: cannot open " + tg.vocab_file);
        std::vector<int32_t> ids;
        int32_t id;
        while (std::fread(&id, 4, 1, vf) == 1) ids.push_back(id);
        std::fclose(vf);
        const TensorInfo& ht = tg.gguf->need("output.weight");
        if (ht.type != TensorType::Q6_K || ht.shape[0] != N || ids.empty() || ids.size() % 16 != 0)
            throw std::runtime_error("drafter: the head or the draft vocabulary is not what it expects");
        const uint64_t rb = (uint64_t)N / 256 * 210;
        std::vector<uint8_t> rows(ids.size() * rb);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= ht.shape[1])
                throw std::runtime_error("drafter: draft vocabulary id out of range");
            std::memcpy(rows.data() + i * rb, tg.gguf->data(ht) + (uint64_t)ids[i] * rb, rb);
        }
        I.nvocab = (int)ids.size();
        if (I.nvocab % TOPP != 0) throw std::runtime_error("drafter: the draft vocabulary must split into 32 parts");
        uint8_t* raw = nullptr;
        ck(cudaMalloc(&raw, rows.size()), "head rows");
        ck(cudaMemcpy(raw, rows.data(), rows.size(), cudaMemcpyHostToDevice), "head rows");
        I.head = I.dalloc<uint8_t>(tiled_q6k_bytes(I.nvocab, N));
        tile_q6k(raw, I.nvocab, N, I.head, nullptr);
        ck(cudaDeviceSynchronize(), "head tile");
        cudaFree(raw);
        I.vocab = I.dalloc<int32_t>(ids.size());
        ck(cudaMemcpy(I.vocab, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "vocab");
    }
    I.qt.frag = I.dalloc<uint4>(qact_frag_bytes(NTAP * N) / 16);
    I.qt.scale = I.dalloc<float4>(qact_scale_bytes(NTAP * N) / 16);
    for (QAct* q : {&I.qa, &I.qb}) {
        q->frag = I.dalloc<uint4>(qact_frag_bytes(FF) / 16);
        q->scale = I.dalloc<float4>(qact_scale_bytes(FF) / 16);
    }
    I.fcy = I.dalloc<float>(MAXR * N);
    I.cxn = I.dalloc<float>(MAXR * N);
    I.kvy = I.dalloc<float>(MAXR * 2 * NKV * HD);
    I.h = I.dalloc<float>(BR * N);
    I.xn = I.dalloc<float>(BR * N);
    I.dyn = I.dalloc<float>(BR * CS);
    I.xc = I.dalloc<float>(BR * N);
    I.qkvy = I.dalloc<float>(BR * QKV);
    I.att = I.dalloc<float>(BR * NH * HD);
    I.o = I.dalloc<float>(BR * N);
    I.gu = I.dalloc<float>(BR * 2 * FF);
    I.mlp = I.dalloc<float>(BR * N);
    I.fn = I.dalloc<float>(BR * N);
    I.logits = I.dalloc<float>((size_t)BR * I.nvocab);
    I.partv = I.dalloc<float>(BR * TOPP * TOPK);
    I.apart = I.dalloc<float>((size_t)AMAXCH * NH * BR * (HD + 2));
    I.parti = I.dalloc<int32_t>(BR * TOPP * TOPK);
    I.topv = I.dalloc<float>(BR * TOPK);
    I.topt = I.dalloc<int32_t>(BR * TOPK);
    I.hsel = I.dalloc<float>(BR * RANK);
    I.drafts = I.dalloc<int32_t>((size_t)MAXS * ND);
    I.probs = I.dalloc<float>((size_t)MAXS * ND);
    I.meta = I.dalloc<int32_t>(4 * MAXS);
    I.bm = I.dalloc<int32_t>(4 * MAXS);
    I.ctx_in = I.dalloc<float>((size_t)MAXR * NTAP * N);
    ck(cudaMallocHost(&I.h_meta, 4 * MAXS * sizeof(int32_t)), "pinned");
    ck(cudaMallocHost(&I.h_bm, 4 * MAXS * sizeof(int32_t)), "pinned");
    ck(cudaMallocHost(&I.h_out, 2 * ND * sizeof(int32_t)), "pinned");
    ck(cudaStreamCreateWithFlags(&I.ds, cudaStreamNonBlocking), "stream");
    for (cudaEvent_t* e : {&I.in, &I.out, &I.staged}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
}

Drafter::~Drafter() = default;

const std::vector<int>& Drafter::tap_layers() const {
    return p_->taps;
}
const int32_t* Drafter::drafts() const {
    return p_->drafts;
}
const float* Drafter::probs() const {
    return p_->probs;
}
const float* Drafter::final_rows() const {
    return p_->fn;
}
const float* Drafter::candidate_logits() const {
    return p_->topv + TOPK;
}
const int32_t* Drafter::candidate_tokens() const {
    return p_->topt + TOPK;
}
uint64_t Drafter::draft_bytes() const {
    const uint64_t layer = tiled_q8_bytes(CS, N) * 2 + tiled_q8_bytes(QKV, N) + tiled_q8_bytes(N, NH * HD) +
                           tiled_q8_bytes(2 * FF, N) + tiled_q8_bytes(N, FF);
    return L * layer + tiled_q8_bytes(RANK, N) + tiled_q6k_bytes(p_->nvocab, N);
}
const float* Drafter::selector_rows() const {
    return p_->hsel + RANK;
}

void Drafter::Impl::record_context(int n, int sl) {
    const int32_t* meta = this->meta + 4 * sl;
    quantize_act(ctx_in, n, NTAP * N, qt, ds);
    mmv_q8(fc, N, NTAP * N, qt, fcy, ds);
    k_rms<<<n, 256, 0, ds>>>(fcy, hidden_norm, cxn);
    quantize_act(cxn, n, N, qa, ds);
    for (int l = 0; l < L; ++l) {
        const Layer& y = Ls[l];
        // the k and v rows of the stacked q/k/v matrix: tiles NH * HD / 8 onward
        mmv_q8(y.qkv + tiled_q8_bytes(NH * HD, N), 2 * NKV * HD, N, qa, kvy, ds);
        k_ring<<<dim3(n, NKV), HD, 0, ds>>>(kvy, y.kn, meta, y.rk[sl], y.rv[sl]);
    }
    check("context");
}

void Drafter::Impl::quant(const float* x, int R, int K, bool swiglu) {
    for (int r = 0; r < R; r += MAXR) {
        QAct& q = r == 0 ? qa : qb;
        const int n = std::min(MAXR, R - r);
        if (swiglu)
            quantize_act_batch(x + (int64_t)r * 2 * K, n, K, q, nullptr, 1, 0, true, ds);
        else
            quantize_act(x + (int64_t)r * K, n, K, q, ds);
    }
}
void Drafter::Impl::mm(const uint8_t* W, int rows, int K, int R, float* y) {
    if (R > MAXR)
        mmv_q8_pair(W, rows, K, qa, qb, y, y + (int64_t)MAXR * rows, ds);
    else
        mmv_q8(W, rows, K, qa, y, ds);
}

// a draft of G groups (one session's block each): the blocks' rows together through every layer, the head and top 16
// of every row, then each session's selector walk
void Drafter::Impl::record_draft(int G) {
    const int R = G * B;
    k_embed<<<R, 256, 0, ds>>>(embd, embd_type, embd_rb, bm, mask, h);
    k_rms<<<R, 256, 0, ds>>>(h, Ls[0].in_ln, xn);
    for (int l = 0; l < L; ++l) {
        const Layer& y = Ls[l];
        const float* next = l + 1 < L ? Ls[l + 1].in_ln : norm;
        Rings rings;
        for (int i = 0; i < MAXS; ++i) rings.k[i] = y.rk[i], rings.v[i] = y.rv[i];
        quant(xn, R, N);
        mm(y.akp, CS, N, R, dyn);
        k_conv<<<dim3(R, N / 256), 256, 0, ds>>>(xn, dyn, 0, y.abase, nullptr, xc);
        quant(xc, R, N);
        mm(y.qkv, QKV, N, R, qkvy);
        k_qk<<<dim3(R, NH + NKV), HD, 0, ds>>>(qkvy, y.qn, y.kn, bm);
        k_attn_part<<<dim3(AMAXCH, NKV, R / ARG), 256, 0, ds>>>(qkvy, rings, bm, apart);
        k_attn_merge<<<dim3(NH, R), HD, 0, ds>>>(apart, bm, att);
        quant(att, R, NH * HD);
        mm(y.o, N, NH * HD, R, o);
        k_conv<<<dim3(R, N / 256), 256, 0, ds>>>(o, dyn, CS / 2, y.abase + 2 * N, h, h);
        k_rms<<<R, 256, 0, ds>>>(h, y.post_ln, xn);
        quant(xn, R, N);
        mm(y.mkp, CS, N, R, dyn);
        k_conv<<<dim3(R, N / 256), 256, 0, ds>>>(xn, dyn, 0, y.mbase, nullptr, xc);
        quant(xc, R, N);
        mm(y.gu, 2 * FF, N, R, gu);
        quant(gu, R, FF, true);
        mm(y.down, N, FF, R, mlp);
        k_conv<<<dim3(R, N / 256), 256, 0, ds>>>(mlp, dyn, CS / 2, y.mbase + 2 * N, h, h);
        k_rms<<<R, 256, 0, ds>>>(h, next, l + 1 < L ? xn : fn);
    }
    // every row of the final norm: the head over the draft vocabulary, its top 16, the selector projection
    quant(fn, R, N);
    if (R > MAXR)
        mmv_q6k_pair(head, nvocab, N, qa, qb, logits, logits + (int64_t)MAXR * nvocab, ds);
    else
        mmv_q6k(head, nvocab, N, qa, logits, ds);
    mm(hp, RANK, N, R, hsel);
    k_top16<<<dim3(R, TOPP), 256, 0, ds>>>(logits, nullptr, nvocab / TOPP, nullptr, partv, parti);
    k_top16<<<dim3(R, 1), 256, 0, ds>>>(partv, parti, TOPP * TOPK, vocab, topv, topt);
    k_select<<<G, 256, 0, ds>>>(hsel, topv, topt, pred, succ, bm, drafts, probs);
    check("draft");
}

void Drafter::Impl::run(cudaGraphExec_t g, cudaStream_t st, int sl, const float* taps, int n) {
    if (st != ds) {
        ck(cudaEventRecord(in, st), "order");
        ck(cudaStreamWaitEvent(ds, in), "order");
    }
    if (taps != nullptr)
        ck(cudaMemcpyAsync(ctx_in, taps, (size_t)n * NTAP * N * sizeof(float), cudaMemcpyDeviceToDevice, ds), "taps");
    if (sl >= 0)
        ck(cudaMemcpyAsync(meta + 4 * sl, h_meta + 4 * sl, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, ds), "meta");
    else
        ck(cudaMemcpyAsync(bm, h_bm, 4 * MAXS * sizeof(int32_t), cudaMemcpyHostToDevice, ds), "draft groups");
    ck(cudaEventRecord(staged, ds), "meta");
    ck(cudaGraphLaunch(g, ds), "launch");
    if (st != ds) {
        ck(cudaEventRecord(out, ds), "order");
        ck(cudaStreamWaitEvent(st, out), "order");
    }
}

// captures `record` on the drafter's stream into *g once
template <class F>
void capture(cudaStream_t ds, cudaGraphExec_t* g, F record) {
    if (*g != nullptr) return;
    cudaGraph_t gr;
    ck(cudaStreamBeginCapture(ds, cudaStreamCaptureModeThreadLocal), "capture");
    record();
    ck(cudaStreamEndCapture(ds, &gr), "end capture");
    ck(cudaGraphInstantiate(g, gr, 0), "instantiate");
    cudaGraphDestroy(gr);
}

void Drafter::context(const float* taps, int n, int pos0, cudaStream_t st, int slot) {
    Impl& I = *p_;
    if (n < 1 || n > MAXR) throw std::runtime_error("drafter: 1 to 16 context rows a call");
    if (slot < 0 || slot >= I.sessions) throw std::runtime_error("drafter: no such session");
    capture(I.ds, &I.ctx_graph[slot][n], [&] { I.record_context(n, slot); });
    ck(cudaEventSynchronize(I.staged), "staging");
    I.h_meta[4 * slot + 2] = pos0;
    I.run(I.ctx_graph[slot][n], st, slot, taps, n);
}

void Drafter::draft(int anchor, int s, int slot) {
    draft_batch(&slot, &anchor, &s, 1);
}

void Drafter::draft_batch(const int* slots, const int* anchors, const int* s, int G) {
    Impl& I = *p_;
    if (G < 1 || G > MAXS) throw std::runtime_error("drafter: 1 to 4 sessions a draft");
    for (int g = 0; g < G; ++g) {
        if (slots[g] < 0 || slots[g] >= I.sessions) throw std::runtime_error("drafter: no such session");
        for (int h = 0; h < g; ++h)
            if (slots[h] == slots[g]) throw std::runtime_error("drafter: a session twice in one draft");
    }
    capture(I.ds, &I.draft_graph[G], [&] { I.record_draft(G); });
    ck(cudaEventSynchronize(I.staged), "staging");
    for (int g = 0; g < G; ++g) {
        I.h_bm[4 * g] = slots[g];
        I.h_bm[4 * g + 1] = anchors[g];
        I.h_bm[4 * g + 2] = s[g];
    }
    I.run(I.draft_graph[G], I.ds, -1);
}

void Drafter::read(int32_t* drafts, float* probs, int slot) {
    Impl& I = *p_;
    ck(cudaMemcpyAsync(I.h_out, I.drafts + ND * slot, ND * sizeof(int32_t), cudaMemcpyDeviceToHost, I.ds), "drafts");
    ck(cudaMemcpyAsync(I.h_out + ND, I.probs + ND * slot, ND * sizeof(float), cudaMemcpyDeviceToHost, I.ds), "probs");
    ck(cudaStreamSynchronize(I.ds), "drafts");
    std::memcpy(drafts, I.h_out, ND * sizeof(int32_t));
    std::memcpy(probs, I.h_out + ND, ND * sizeof(float));
}

}  // namespace q4
