#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
constexpr int B = Drafter::kBlock, ND = Drafter::kDrafts, MAXR = Drafter::kMaxRows;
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
__device__ float block_max(float v) {
    __shared__ float s[32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if (lane == 0) s[w] = v;
    __syncthreads();
    v = lane < (int)(blockDim.x >> 5) ? s[lane] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// the block's tokens: the anchor, then mask tokens
__global__ void k_embed(const uint8_t* E, int type, uint64_t rb, int anchor, int mask, float* h) {
    const int r = blockIdx.x;
    const uint8_t* row = E + (uint64_t)(r == 0 ? anchor : mask) * rb;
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

// The grouped dynamic 2-tap convolution over the block's rows: out[b][c] = resid[b][c] + sum over o in {0, 1} with
// b - o >= 0 of (base[o][c] + dyn[b][o][c / 16]) x[b - o][c]; dyn rows of CS, this convolution's half at dyn_off.
__global__ void k_conv(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_off,
                       const float* __restrict__ base, const float* resid, float* out) {
    const int b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o)
        if (b - o >= 0)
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

// the block's q and k heads (rows of QKV: q heads, k heads, v heads), at positions s + row
__global__ void k_qk(float* qkv, const float* qn, const float* kn, int s) {
    const int r = blockIdx.x, h = blockIdx.y;
    float* x = qkv + (int64_t)r * QKV + h * HD;
    norm_rope(x, h < NH ? qn : kn, s + r);
}

// context rows: k (normed, roped) and v into the ring slot of each row's position; kv rows of [k heads | v heads]
__global__ void k_ring(float* kv, const float* kn, int pos0, float* rk, float* rv) {
    const int r = blockIdx.x, h = blockIdx.y, p = pos0 + r;
    float* k = kv + (int64_t)r * 2 * NKV * HD + h * HD;
    norm_rope(k, kn, p);
    const int slot = p & (RING - 1);
    rk[((int64_t)h * RING + slot) * HD + threadIdx.x] = k[threadIdx.x];
    rv[((int64_t)h * RING + slot) * HD + threadIdx.x] = kv[(int64_t)r * 2 * NKV * HD + (NKV + h) * HD + threadIdx.x];
}

// Attention of block row r (position s + r), query head h, over the context rows of the window before the block
// (positions p in (s + r - WIN, s)) and all of the block's rows. A block of 128 per (head, row).
__global__ void __launch_bounds__(128) k_attn(const float* __restrict__ qkv, const float* __restrict__ rk,
                                              const float* __restrict__ rv, int s, float* __restrict__ out) {
    __shared__ float q[HD], p[WIN + B];
    const int h = blockIdx.x, r = blockIdx.y, kvh = h / (NH / NKV), t = threadIdx.x;
    const int lo = max(0, s + r - WIN + 1), nctx = s - lo, nk = nctx + B;
    q[t] = qkv[(int64_t)r * QKV + h * HD + t] * rsqrtf((float)HD);
    __syncthreads();
    for (int k = t; k < nk; k += 128) {
        const float* kr = k < nctx ? rk + ((int64_t)kvh * RING + ((lo + k) & (RING - 1))) * HD
                                   : qkv + (int64_t)(k - nctx) * QKV + (NH + kvh) * HD;
        float a = 0.0f;
        for (int d = 0; d < HD; d += 4) {
            const float4 kv = *reinterpret_cast<const float4*>(kr + d);
            a += q[d] * kv.x + q[d + 1] * kv.y + q[d + 2] * kv.z + q[d + 3] * kv.w;
        }
        p[k] = a;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int k = t; k < nk; k += 128) m = fmaxf(m, p[k]);
    m = block_max(m);
    float z = 0.0f;
    for (int k = t; k < nk; k += 128) {
        p[k] = __expf(p[k] - m);
        z += p[k];
    }
    z = block_sum(z);
    float o = 0.0f;
    for (int k = 0; k < nk; ++k) {
        const float* vr = k < nctx ? rv + ((int64_t)kvh * RING + ((lo + k) & (RING - 1))) * HD
                                   : qkv + (int64_t)(k - nctx) * QKV + (NH + NKV + kvh) * HD;
        o = fmaf(p[k], vr[t], o);
    }
    out[(int64_t)r * NH * HD + h * HD + t] = o / z;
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

// The selector's greedy walk over the draft rows: row i scores each of its 16 candidates as its logit plus
// succ[cand] . (pred[prev] * hp[i]), takes the best (and its softmax probability over the 16) and moves on.
__global__ void __launch_bounds__(256)
    k_select(const float* __restrict__ hp, const float* __restrict__ val, const int32_t* __restrict__ tok,
             const __nv_bfloat16* __restrict__ pred, const __nv_bfloat16* __restrict__ succ, int anchor,
             int32_t* drafts, float* probs) {
    __shared__ float vp[RANK], sc[TOPK];
    __shared__ int prev;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    if (t == 0) prev = anchor;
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
        float *rk, *rv;
    };
    Layer Ls[L];
    uint8_t *fc, *hp, *head;
    float *hidden_norm, *norm;
    __nv_bfloat16 *pred, *succ;
    int32_t* vocab;
    QAct qt, qa;
    float *fcy, *cxn, *kvy, *h, *xn, *dyn, *xc, *qkvy, *att, *o, *gu, *mlp, *fn, *logits, *partv, *topv, *hsel, *probs;
    int32_t *parti, *topt, *drafts;

    std::vector<void*> owned;  // every device allocation, freed with the drafter

    explicit Impl(const std::string& path) : pack(path) {}
    ~Impl() {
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

Drafter::Drafter(const std::string& path, const DrafterTarget& tg) : p_(new Impl(path)) {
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
        y.rk = I.dalloc<float>((size_t)NKV * RING * HD);
        y.rv = I.dalloc<float>((size_t)NKV * RING * HD);
        ck(cudaMemset(y.rk, 0, (size_t)NKV * RING * HD * 4), "ring");
        ck(cudaMemset(y.rv, 0, (size_t)NKV * RING * HD * 4), "ring");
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
    I.qa.frag = I.dalloc<uint4>(qact_frag_bytes(FF) / 16);
    I.qa.scale = I.dalloc<float4>(qact_scale_bytes(FF) / 16);
    I.fcy = I.dalloc<float>(MAXR * N);
    I.cxn = I.dalloc<float>(MAXR * N);
    I.kvy = I.dalloc<float>(MAXR * 2 * NKV * HD);
    I.h = I.dalloc<float>(B * N);
    I.xn = I.dalloc<float>(B * N);
    I.dyn = I.dalloc<float>(B * CS);
    I.xc = I.dalloc<float>(B * N);
    I.qkvy = I.dalloc<float>(B * QKV);
    I.att = I.dalloc<float>(B * NH * HD);
    I.o = I.dalloc<float>(B * N);
    I.gu = I.dalloc<float>(B * 2 * FF);
    I.mlp = I.dalloc<float>(B * N);
    I.fn = I.dalloc<float>(B * N);
    I.logits = I.dalloc<float>((size_t)ND * I.nvocab);
    I.partv = I.dalloc<float>(ND * TOPP * TOPK);
    I.parti = I.dalloc<int32_t>(ND * TOPP * TOPK);
    I.topv = I.dalloc<float>(ND * TOPK);
    I.topt = I.dalloc<int32_t>(ND * TOPK);
    I.hsel = I.dalloc<float>(ND * RANK);
    I.drafts = I.dalloc<int32_t>(ND);
    I.probs = I.dalloc<float>(ND);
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
    return p_->topv;
}
const int32_t* Drafter::candidate_tokens() const {
    return p_->topt;
}
const float* Drafter::selector_rows() const {
    return p_->hsel;
}

void Drafter::context(const float* taps, int n, int pos0, cudaStream_t st) {
    Impl& I = *p_;
    if (n < 1 || n > MAXR) throw std::runtime_error("drafter: 1 to 16 context rows a call");
    quantize_act(taps, n, NTAP * N, I.qt, st);
    mmv_q8(I.fc, N, NTAP * N, I.qt, I.fcy, st);
    k_rms<<<n, 256, 0, st>>>(I.fcy, I.hidden_norm, I.cxn);
    quantize_act(I.cxn, n, N, I.qa, st);
    for (int l = 0; l < L; ++l) {
        const Impl::Layer& y = I.Ls[l];
        // the k and v rows of the stacked q/k/v matrix: tiles NH * HD / 8 onward
        mmv_q8(y.qkv + tiled_q8_bytes(NH * HD, N), 2 * NKV * HD, N, I.qa, I.kvy, st);
        k_ring<<<dim3(n, NKV), HD, 0, st>>>(I.kvy, y.kn, pos0, y.rk, y.rv);
    }
    check("context");
}

void Drafter::draft(int anchor, int s, cudaStream_t st) {
    Impl& I = *p_;
    k_embed<<<B, 256, 0, st>>>(I.embd, I.embd_type, I.embd_rb, anchor, I.mask, I.h);
    k_rms<<<B, 256, 0, st>>>(I.h, I.Ls[0].in_ln, I.xn);
    for (int l = 0; l < L; ++l) {
        const Impl::Layer& y = I.Ls[l];
        const float* next = l + 1 < L ? I.Ls[l + 1].in_ln : I.norm;
        quantize_act(I.xn, B, N, I.qa, st);
        mmv_q8(y.akp, CS, N, I.qa, I.dyn, st);
        k_conv<<<dim3(B, N / 256), 256, 0, st>>>(I.xn, I.dyn, 0, y.abase, nullptr, I.xc);
        quantize_act(I.xc, B, N, I.qa, st);
        mmv_q8(y.qkv, QKV, N, I.qa, I.qkvy, st);
        k_qk<<<dim3(B, NH + NKV), HD, 0, st>>>(I.qkvy, y.qn, y.kn, s);
        k_attn<<<dim3(NH, B), 128, 0, st>>>(I.qkvy, y.rk, y.rv, s, I.att);
        quantize_act(I.att, B, NH * HD, I.qa, st);
        mmv_q8(y.o, N, NH * HD, I.qa, I.o, st);
        k_conv<<<dim3(B, N / 256), 256, 0, st>>>(I.o, I.dyn, CS / 2, y.abase + 2 * N, I.h, I.h);
        k_rms<<<B, 256, 0, st>>>(I.h, y.post_ln, I.xn);
        quantize_act(I.xn, B, N, I.qa, st);
        mmv_q8(y.mkp, CS, N, I.qa, I.dyn, st);
        k_conv<<<dim3(B, N / 256), 256, 0, st>>>(I.xn, I.dyn, 0, y.mbase, nullptr, I.xc);
        quantize_act(I.xc, B, N, I.qa, st);
        mmv_q8(y.gu, 2 * FF, N, I.qa, I.gu, st);
        quantize_act_batch(I.gu, B, FF, I.qa, nullptr, 1, 0, true, st);
        mmv_q8(y.down, N, FF, I.qa, I.mlp, st);
        k_conv<<<dim3(B, N / 256), 256, 0, st>>>(I.mlp, I.dyn, CS / 2, y.mbase + 2 * N, I.h, I.h);
        k_rms<<<B, 256, 0, st>>>(I.h, next, l + 1 < L ? I.xn : I.fn);
    }
    // rows 1..7 of the final norm: the head over the draft vocabulary, its top 16, the selector
    quantize_act(I.fn + N, ND, N, I.qa, st);
    mmv_q6k(I.head, I.nvocab, N, I.qa, I.logits, st);
    mmv_q8(I.hp, RANK, N, I.qa, I.hsel, st);
    k_top16<<<dim3(ND, TOPP), 256, 0, st>>>(I.logits, nullptr, I.nvocab / TOPP, nullptr, I.partv, I.parti);
    k_top16<<<dim3(ND, 1), 256, 0, st>>>(I.partv, I.parti, TOPP * TOPK, I.vocab, I.topv, I.topt);
    k_select<<<1, 256, 0, st>>>(I.hsel, I.topv, I.topt, I.pred, I.succ, anchor, I.drafts, I.probs);
    check("draft");
}

}  // namespace q4
