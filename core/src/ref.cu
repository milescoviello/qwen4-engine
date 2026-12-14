// ref.cu - see ref.hpp. GGUF qwen4exp conventions: norm gammas stored as 1 + w, [q | gate] per attention head, [qkv |
// z], [beta | alpha], [down | inject], ssm_a = -exp(A_log), GDN value head h reads key head h % 16).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

#include "gguf.hpp"
#include "quant.cuh"
#include "ref.hpp"

namespace q4 {

#define CK(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            throw std::runtime_error(std::string("cuda: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + \
                                     std::to_string(__LINE__));                                                 \
        }                                                                                                       \
    } while (0)

namespace {

constexpr int NE = 2048, HC = 4, HCD = NE * HC, LR = 256;
constexpr int GDN_KH = 16, GDN_VH = 32, GDN_D = 128, GDN_QKV = 2 * GDN_KH * GDN_D + GDN_VH * GDN_D;  // 8192
constexpr int AH = 16, AKV = 2, AD = 256, NROT = 64;
constexpr int IH = 4, ID = 128, IGROUP = 4, IBUDGET = 2048;
constexpr int NEXP = 256, NUSED = 8, FF = 512;
constexpr float EPS = 1e-6f;

struct Mat {
    const uint8_t* d = nullptr;
    int type = 0;
    int64_t n_in = 0, n_out = 1;
    uint64_t row_bytes = 0;
    uint64_t mat_bytes() const { return row_bytes * (uint64_t)n_out; }
};

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = (int)threadIdx.x < nw ? s[threadIdx.x] : 0.0f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    const float r = s[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float siluf(float x) {
    return x * sigm(x);
}

// y[o] = W[o] . x, one warp per output row
__global__ void k_gemv(Mat W, const float* __restrict__ x, float* __restrict__ y) {
    const int64_t o = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (o >= W.n_out) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* row = W.d + (uint64_t)o * W.row_bytes;
    float acc = 0.0f;
    for (int64_t i = lane; i < W.n_in; i += 32) acc += q4_elem(W.type, row, i) * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[o] = acc;
}

// grouped RMS norm: groups of `n`, each scaled by its slice of w (an F32 vector of groups * n)
__global__ void k_rms_group(const float* __restrict__ x, Mat w, float* __restrict__ y, int n) {
    const float* xg = x + (int64_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / (float)n + EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[(int64_t)blockIdx.x * n + i] = xg[i] * r * (w.d ? q4_elem(w.type, w.d, (int64_t)blockIdx.x * n + i) : 1.0f);
}

// per-head RMS norm in place: head h at x + h * stride, `n` values, one weight vector of n for every head
__global__ void k_rms_heads(float* x, int stride, int n, Mat w) {
    float* xh = x + (int64_t)blockIdx.x * stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xh[i] * xh[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / (float)n + EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xh[i] = xh[i] * r * q4_elem(w.type, w.d, i);
}

// NeoX rope on the first NROT dims of each head (pairs i, i + NROT/2), theta 1e7; text positions (M-RoPE sections
// all carry the same position)
__global__ void k_rope(float* x, int stride, int pos) {
    float* xh = x + (int64_t)blockIdx.x * stride;
    const int i = threadIdx.x;
    if (i >= NROT / 2) return;
    const float inv = powf(1.0e7f, -2.0f * (float)i / (float)NROT);
    const float a = (float)pos * inv;
    const float c = cosf(a), s = sinf(a);
    const float x0 = xh[i], x1 = xh[i + NROT / 2];
    xh[i] = x0 * c - x1 * s;
    xh[i + NROT / 2] = x1 * c + x0 * s;
}

__global__ void k_embed(Mat E, int tok, float* res) {
    const uint8_t* row = E.d + (uint64_t)tok * E.row_bytes;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NE; i += gridDim.x * blockDim.x) {
        const float v = q4_elem(E.type, row, i);
        for (int s = 0; s < HC; ++s) res[s * NE + i] = v;
    }
}

__global__ void k_scale_silu(float* x, int n, float sc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = siluf(x[i] * sc);
}

// mixed[i] = mean_s xn[s][i] * sigmoid(gate[s][i])
__global__ void k_hc_mixed(const float* xn, const float* gate, float* mixed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NE) return;
    float a = 0.0f;
    for (int s = 0; s < HC; ++s) a += xn[s * NE + i] * sigm(gate[s * NE + i]);
    mixed[i] = a * (1.0f / HC);
}

// res[s][i] += 2 sigmoid(inject[s] / 4) out[i]
__global__ void k_hc_combine(float* res, const float* out, const float* inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NE) return;
    for (int s = 0; s < HC; ++s) res[s * NE + i] += 2.0f * sigm(inject[s] * (1.0f / HC)) * out[i];
}

// GDN depthwise causal conv (kernel 4) + silu; state holds the previous 3 inputs per channel (oldest first)
__global__ void k_gdn_conv(const float* in, float* state, Mat w, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_QKV) return;
    const float x[4] = {state[0 * GDN_QKV + c], state[1 * GDN_QKV + c], state[2 * GDN_QKV + c], in[c]};
    float a = 0.0f;
    for (int k = 0; k < 4; ++k) a += q4_elem(w.type, w.d, (int64_t)c * 4 + k) * x[k];
    out[c] = siluf(a);
    state[0 * GDN_QKV + c] = x[1];
    state[1 * GDN_QKV + c] = x[2];
    state[2 * GDN_QKV + c] = x[3];
}

// one block per value head, thread j owns column j of the 128 x 128 state S[i][j] (i: key dim, j: value dim)
__global__ void k_gdn_step(const float* conv, const float* ba, Mat dt, Mat a_neg, float* S_all, float* o_all) {
    const int h = blockIdx.x, j = threadIdx.x, kh = h % GDN_KH;
    __shared__ float q[GDN_D], k[GDN_D];
    const float qv = conv[kh * GDN_D + j], kv = conv[GDN_KH * GDN_D + kh * GDN_D + j];
    const float qn = block_sum(qv * qv), kn = block_sum(kv * kv);
    q[j] = qv * rsqrtf(qn + EPS) * rsqrtf((float)GDN_D);
    k[j] = kv * rsqrtf(kn + EPS);
    __syncthreads();
    const float v = conv[2 * GDN_KH * GDN_D + h * GDN_D + j];
    const float beta = sigm(ba[h]);
    const float al = ba[GDN_VH + h] + q4_elem(dt.type, dt.d, h);
    const float sp = al > 20.0f ? al : log1pf(expf(al));
    const float decay = expf(sp * q4_elem(a_neg.type, a_neg.d, h));
    float* S = S_all + (int64_t)h * GDN_D * GDN_D;
    float kvm = 0.0f;
    for (int i = 0; i < GDN_D; ++i) {
        const float s = S[i * GDN_D + j] * decay;
        S[i * GDN_D + j] = s;
        kvm += s * k[i];
    }
    const float delta = (v - kvm) * beta;
    float o = 0.0f;
    for (int i = 0; i < GDN_D; ++i) {
        const float s = S[i * GDN_D + j] + k[i] * delta;
        S[i * GDN_D + j] = s;
        o += s * q[i];
    }
    o_all[h * GDN_D + j] = o;
}

// gated RMS norm per value head: o * rsqrt(mean o^2 + eps) * w * sigmoid(z)
__global__ void k_gdn_norm(float* o, const float* z, Mat w) {
    const int h = blockIdx.x, j = threadIdx.x;
    const float v = o[h * GDN_D + j];
    const float ss = block_sum(v * v);
    o[h * GDN_D + j] = v * rsqrtf(ss / GDN_D + EPS) * q4_elem(w.type, w.d, j) * sigm(z[h * GDN_D + j]);
}

// attention of one token over `n_sel` cached tokens `sel` (or 0..n_all-1 when sel is null); one block per q head
__global__ void k_attn(const float* qg, const float* Kc, const float* Vc, const int32_t* sel, int n, float* out) {
    const int h = blockIdx.x, kvh = h / (AH / AKV);
    const float* q = qg + h * 2 * AD;
    extern __shared__ float sc[];
    const float scale = rsqrtf((float)AD);
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        const int cell = sel ? sel[t] : t;
        const float* kk = Kc + ((int64_t)cell * AKV + kvh) * AD;
        float a = 0.0f;
        for (int d = 0; d < AD; ++d) a += q[d] * kk[d];
        sc[t] = a * scale;
    }
    __syncthreads();
    __shared__ float red[32];
    float m = -INFINITY;
    for (int t = threadIdx.x; t < n; t += blockDim.x) m = fmaxf(m, sc[t]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mm = red[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w) mm = fmaxf(mm, red[w]);
        red[0] = mm;
    }
    __syncthreads();
    m = red[0];
    __syncthreads();
    float s = 0.0f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        sc[t] = expf(sc[t] - m);
        s += sc[t];
    }
    s = block_sum(s);
    const float inv = 1.0f / s;
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        float a = 0.0f;
        for (int t = 0; t < n; ++t) {
            const int cell = sel ? sel[t] : t;
            a += sc[t] * Vc[((int64_t)cell * AKV + kvh) * AD + d];
        }
        out[h * AD + d] = a * inv * sigm(q[AD + d]);  // times sigmoid(gate)
    }
}

// the oracle's activation rounding: per 32 values d = amax / 127, q = round(x / d), d read as fp16
__global__ void k_q8_1(const float* x, float* xq, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float q = amax == 0.0f ? 0.0f : roundf(v / d);
    if (i < n) xq[i] = q * __half2float(__float2half_rn(d));
}
__global__ void k_round_f16(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __half2float(__float2half_rn(x[i]));
}

__global__ void k_swiglu(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = siluf(g[i]) * u[i];
}
__global__ void k_axpy(float* y, const float* x, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void k_axpy_dev(float* y, const float* x, const float* a, int n) {  // y += sigmoid(*a) x
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += sigm(*a) * x[i];
}

// PLE: gate per stream from normed key . normed query, gated value, its norm, the dilated conv; res += output
__global__ void k_ple_gate(const float* keyn, const float* queryn, float* gate) {
    const int s = blockIdx.x;
    float a = 0.0f;
    for (int i = threadIdx.x; i < NE; i += blockDim.x) a += keyn[s * NE + i] * queryn[s * NE + i];
    a = block_sum(a) * rsqrtf((float)NE);
    if (threadIdx.x == 0) {
        const float g = sqrtf(fmaxf(fabsf(a), 1e-6f)) * (a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f));
        gate[s] = g;
    }
}
__global__ void k_ple_gated(const float* gate, const float* value, float* gv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HCD) return;
    gv[i] = sigm(gate[i / NE]) * value[i % NE];
}
// conv: kernel 4, dilation 3, silu; hist holds the previous 9 normed inputs (oldest first)
__global__ void k_ple_conv(const float* gv, const float* gvn, float* hist, Mat w, float* res) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float x[10];
    for (int t = 0; t < 9; ++t) x[t] = hist[t * HCD + c];
    x[9] = gvn[c];
    float a = 0.0f;
    for (int k = 0; k < 4; ++k) a += q4_elem(w.type, w.d, (int64_t)c * 4 + k) * x[9 - 3 * (3 - k)];
    res[c] += gv[c] + siluf(a);
    for (int t = 0; t < 9; ++t) hist[t * HCD + c] = x[t + 1];
}

// indexer: pooled key of a completed group of 4 raw keys: mean, RMS norm (weight), rope at the group's first position
__global__ void k_pool_key(const float* raw4, Mat w, int pos0, float* out) {
    const int j = threadIdx.x;  // 128
    __shared__ float v[ID];
    const float m = 0.25f * (raw4[0 * ID + j] + raw4[1 * ID + j] + raw4[2 * ID + j] + raw4[3 * ID + j]);
    const float ss = block_sum(m * m);
    v[j] = m * rsqrtf(ss / ID + EPS) * q4_elem(w.type, w.d, j);
    __syncthreads();
    float r = v[j];
    if (j < NROT) {
        const int i = j % (NROT / 2);
        const float inv = powf(1.0e7f, -2.0f * (float)i / (float)NROT);
        const float a = (float)pos0 * inv;
        const float c = cosf(a), s = sinf(a);
        r = j < NROT / 2 ? v[j] * c - v[j + NROT / 2] * s : v[j] * c + v[j - NROT / 2] * s;
    }
    out[j] = r;
}
// score of each complete group g: sum over heads of relu(q_h . k_g) / sqrt(128)
__global__ void k_index_scores(const float* q, const float* pooled, int n_groups, float* scores) {
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    float tot = 0.0f;
    for (int h = 0; h < IH; ++h) {
        float a = 0.0f;
        for (int d = lane; d < ID; d += 32) a += q[h * ID + d] * pooled[(int64_t)g * ID + d];
        a = warp_sum(a);
        tot += fmaxf(a, 0.0f);
    }
    if (lane == 0) scores[g] = tot * rsqrtf((float)ID);
}

int blocks(int64_t n, int t) {
    return (int)((n + t - 1) / t);
}

}  // namespace

struct RefModel::Impl {
    GgufFile f;
    RefOptions opt;
    uint8_t* arena = nullptr;
    std::map<std::string, Mat> mats;
    struct Layer {
        bool recr = false, ple = false;
        Mat hcan, hcaup, hcadi, hcfn, hcfup, hcfdi;
        Mat qkvz, ba, conv, dt, a, snorm, sout;
        Mat wq, wk, wv, wo, qn, kn, iq, ik, iqn, ikn;
        Mat router, ge, ue, de, gs, us, ds, gis;
        Mat plek, plev, plenk, plenq, plenc, pleconv;
    };
    std::vector<Layer> L;
    Mat embd, out, ohn, ohd, ohu;
    const TensorInfo* ple_table = nullptr;
    std::vector<int64_t> ple_mult, ple_off, ple_vs;
    int64_t eos = 248044;

    // state
    float *res, *xn, *loinj, *gate, *mixed, *mout, *qkvz, *ba, *conv_out, *gdn_o, *qg, *kk, *vv, *iqb, *ikb, *attn,
        *router, *eg, *eu, *eh, *ey, *shg, *logits, *ple_e, *ple_k, *ple_kn, *ple_qn, *ple_v, *ple_g, *ple_gv, *ple_gvn,
        *ple_hist, *scores, *xq;
    int32_t* sel;
    std::vector<float*> conv_state, S, Kc, Vc, raw_k, pooled;
    std::vector<int32_t> history, routing;

    explicit Impl(const RefOptions& o) : f(o.gguf), opt(o) {}

    Mat mat(const std::string& name, const uint8_t* base, const std::map<std::string, uint64_t>& off) {
        const TensorInfo& t = f.need(name);
        Mat m;
        m.d = base + off.at(name);
        m.type = (int)t.type;
        m.n_in = t.shape[0];
        m.n_out = t.shape.size() > 1 ? t.shape[1] : 1;
        const int be = q4_block_elems(m.type), bb = q4_block_bytes(m.type);
        if (bb == 0) throw std::runtime_error("ref: unsupported type for " + name);
        m.row_bytes = (uint64_t)(m.n_in / be) * bb;
        return m;
    }
};

RefModel::RefModel(const RefOptions& o) : p_(new Impl(o)) {
    Impl& I = *p_;
    GgufFile& f = I.f;
    // every trunk tensor except the n-gram table goes to VRAM
    std::vector<const TensorInfo*> up;
    uint64_t total = 0;
    for (const auto& t : f.tensors()) {
        if (t.name == "per_layer_token_embd.weight") continue;
        if (t.name.rfind("blk.40.", 0) == 0) continue;  // the MTP block
        up.push_back(&t);
        total += (t.bytes + 255) / 256 * 256;
    }
    CK(cudaMalloc(&I.arena, total));
    std::map<std::string, uint64_t> off;
    uint64_t at = 0;
    for (const TensorInfo* t : up) {
        off[t->name] = at;
        CK(cudaMemcpy(I.arena + at, f.data(*t), t->bytes, cudaMemcpyHostToDevice));
        at += (t->bytes + 255) / 256 * 256;
    }
    std::fprintf(stderr, "ref: %.2f GiB of weights in VRAM\n", total / 1073741824.0);
    auto M = [&](const std::string& n) { return I.mat(n, I.arena, off); };
    I.embd = M("token_embd.weight");
    I.out = M("output.weight");
    I.ohn = M("output_hc_norm.weight");
    I.ohd = M("output_hc_down.weight");
    I.ohu = M("output_hc_up.weight");
    const auto recr = f.get_ints("qwen4exp.attention.recurrent_layers");
    I.L.resize(40);
    for (int il = 0; il < 40; ++il) {
        auto& l = I.L[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        l.recr = recr[il] != 0;
        l.hcan = M(b + "hc_attn_norm.weight");
        l.hcaup = M(b + "hc_attn_up.weight");
        l.hcadi = M(b + "hc_attn_down_inject.weight");
        l.hcfn = M(b + "hc_ffn_norm.weight");
        l.hcfup = M(b + "hc_ffn_up.weight");
        l.hcfdi = M(b + "hc_ffn_down_inject.weight");
        if (l.recr) {
            l.qkvz = M(b + "attn_qkv_gate.weight");
            l.ba = M(b + "ssm_beta_alpha.weight");
            l.conv = M(b + "ssm_conv1d.weight");
            l.dt = M(b + "ssm_dt.bias");
            l.a = M(b + "ssm_a");
            l.snorm = M(b + "ssm_norm.weight");
            l.sout = M(b + "ssm_out.weight");
        } else {
            l.wq = M(b + "attn_q.weight");
            l.wk = M(b + "attn_k.weight");
            l.wv = M(b + "attn_v.weight");
            l.wo = M(b + "attn_output.weight");
            l.qn = M(b + "attn_q_norm.weight");
            l.kn = M(b + "attn_k_norm.weight");
            l.iq = M(b + "indexer.q_proj.weight");
            l.ik = M(b + "indexer.k_proj.weight");
            l.iqn = M(b + "indexer.q_norm.weight");
            l.ikn = M(b + "indexer.k_norm.weight");
        }
        l.router = M(b + "ffn_gate_inp.weight");
        l.ge = M(b + "ffn_gate_exps.weight");
        l.ue = M(b + "ffn_up_exps.weight");
        l.de = M(b + "ffn_down_exps.weight");
        l.gs = M(b + "ffn_gate_shexp.weight");
        l.us = M(b + "ffn_up_shexp.weight");
        l.ds = M(b + "ffn_down_shexp.weight");
        l.gis = M(b + "ffn_gate_inp_shexp.weight");
        if (f.find(b + "ple_key.weight")) {
            l.ple = true;
            l.plek = M(b + "ple_key.weight");
            l.plev = M(b + "ple_value.weight");
            l.plenk = M(b + "ple_norm_key.weight");
            l.plenq = M(b + "ple_norm_query.weight");
            l.plenc = M(b + "ple_norm_conv.weight");
            l.pleconv = M(b + "ple_conv1d.weight");
        }
    }
    I.ple_table = f.find("per_layer_token_embd.weight");
    I.ple_mult = f.get_ints("qwen4exp.ple.layer_multipliers");
    I.ple_off = f.get_ints("qwen4exp.ple.head_offsets");
    I.ple_vs = f.get_ints("qwen4exp.ple.head_vocab_sizes");

    auto A = [&](size_t n) {
        float* p;
        CK(cudaMalloc(&p, n * sizeof(float)));
        CK(cudaMemset(p, 0, n * sizeof(float)));
        return p;
    };
    I.res = A(HCD);
    I.xn = A(HCD);
    I.loinj = A(LR + HC);
    I.gate = A(HCD);
    I.mixed = A(NE);
    I.mout = A(NE);
    I.qkvz = A(GDN_QKV + GDN_VH * GDN_D);
    I.ba = A(2 * GDN_VH);
    I.conv_out = A(GDN_QKV);
    I.gdn_o = A(GDN_VH * GDN_D);
    I.qg = A(AH * 2 * AD);
    I.kk = A(AKV * AD);
    I.vv = A(AKV * AD);
    I.iqb = A(IH * ID);
    I.ikb = A(ID);
    I.attn = A(AH * AD);
    I.router = A(NEXP);
    I.eg = A(FF);
    I.eu = A(FF);
    I.eh = A(FF);
    I.ey = A(NE);
    I.shg = A(1);
    I.logits = A(I.out.n_out);
    I.ple_e = A(NE);
    I.ple_k = A(HCD);
    I.ple_kn = A(HCD);
    I.ple_qn = A(HCD);
    I.ple_v = A(NE);
    I.ple_g = A(HC);
    I.ple_gv = A(HCD);
    I.ple_gvn = A(HCD);
    I.ple_hist = A(9 * HCD);
    I.scores = A(o.max_ctx / IGROUP + 1);
    I.xq = A(16384);
    CK(cudaMalloc(&I.sel, (o.max_ctx + 8) * sizeof(int32_t)));
    for (int il = 0; il < 40; ++il) {
        if (I.L[il].recr) {
            I.conv_state.push_back(A(3 * GDN_QKV));
            I.S.push_back(A((size_t)GDN_VH * GDN_D * GDN_D));
            I.Kc.push_back(nullptr);
            I.Vc.push_back(nullptr);
            I.raw_k.push_back(nullptr);
            I.pooled.push_back(nullptr);
        } else {
            I.conv_state.push_back(nullptr);
            I.S.push_back(nullptr);
            I.Kc.push_back(A((size_t)o.max_ctx * AKV * AD));
            I.Vc.push_back(A((size_t)o.max_ctx * AKV * AD));
            I.raw_k.push_back(A((size_t)o.max_ctx * ID));
            I.pooled.push_back(A((size_t)(o.max_ctx / IGROUP + 1) * ID));
        }
    }
    I.routing.assign(40 * NUSED, -1);
}

RefModel::~RefModel() = default;
int RefModel::n_vocab() const {
    return (int)p_->out.n_out;
}
const std::vector<int32_t>& RefModel::last_routing() const {
    return p_->routing;
}

void RefModel::forward(int32_t token, int pos, float* logits_host, const DumpFn& dump) {
    Impl& I = *p_;
    auto gemv = [&](const Mat& W, const float* x, float* y) {
        const bool quant = W.type != T_F32 && W.type != T_F16 && W.type != T_BF16;
        if (I.opt.emulate_oracle && quant) {
            k_q8_1<<<blocks(W.n_in, 256), 256>>>(x, I.xq, W.n_in);
            x = I.xq;
        }
        k_gemv<<<blocks(W.n_out, 8), 256>>>(W, x, y);
    };
    auto D = [&](const std::string& n, const float* p, int64_t cnt) {
        if (dump) {
            CK(cudaDeviceSynchronize());
            dump(n, p, cnt);
        }
    };
    I.history.push_back(token);

    k_embed<<<8, 256>>>(I.embd, token, I.res);
    D("hc_init", I.res, HCD);

    // hc_mix: xn = grouped norm, [lo | inject] = down_inject . xn, gate = up . silu(lo / 4), mixed = mean_s xn
    // sigmoid(gate)
    auto hc_mix = [&](const Mat& norm, const Mat& down_inject, const Mat& upm) {
        k_rms_group<<<HC, 256>>>(I.res, norm, I.xn, NE);
        gemv(down_inject, I.xn, I.loinj);
        k_scale_silu<<<1, LR>>>(I.loinj, LR, 1.0f / HC);
        gemv(upm, I.loinj, I.gate);
        k_hc_mixed<<<blocks(NE, 256), 256>>>(I.xn, I.gate, I.mixed);
    };

    for (int il = 0; il < 40; ++il) {
        auto& l = I.L[il];
        const std::string sfx = "-" + std::to_string(il);
        if (l.ple) {
            // n-gram ids: shift 0..2 within the segment since the last EOS before the token (EOS when outside)
            const int n = (int)I.history.size();
            int seg = 0;
            for (int t = n - 2; t >= 0; --t)
                if (I.history[t] == I.eos) {
                    seg = t + 1;
                    break;
                }
            uint64_t tk[3];
            for (int sh = 0; sh < 3; ++sh)
                tk[sh] = (n - 1 - sh >= seg) ? (uint64_t)I.history[n - 1 - sh] : (uint64_t)I.eos;
            std::vector<float> e(NE);
            for (int ng = 2; ng <= 3; ++ng) {
                uint64_t mixed = tk[0] * (uint64_t)I.ple_mult[0];
                for (int p = 1; p < ng; ++p) mixed ^= tk[p] * (uint64_t)I.ple_mult[p];
                for (int hh = 0; hh < 8; ++hh) {
                    const int head = (ng - 2) * 8 + hh;
                    const uint64_t rowi = mixed % (uint64_t)I.ple_vs[head] + (uint64_t)I.ple_off[head];
                    const BlockGeom g = block_geom(I.ple_table->type);
                    const uint64_t rb = (uint64_t)(I.ple_table->shape[0] / g.elems * g.bytes);
                    const uint8_t* row = I.f.data(*I.ple_table) + rowi * rb;
                    for (int j = 0; j < 128; ++j) e[head * 128 + j] = q4_elem((int)I.ple_table->type, row, j);
                }
            }
            CK(cudaMemcpy(I.ple_e, e.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
            gemv(l.plek, I.ple_e, I.ple_k);
            gemv(l.plev, I.ple_e, I.ple_v);
            k_rms_group<<<HC, 256>>>(I.ple_k, l.plenk, I.ple_kn, NE);
            k_rms_group<<<HC, 256>>>(I.res, l.plenq, I.ple_qn, NE);
            k_ple_gate<<<HC, 256>>>(I.ple_kn, I.ple_qn, I.ple_g);
            k_ple_gated<<<blocks(HCD, 256), 256>>>(I.ple_g, I.ple_v, I.ple_gv);
            k_rms_group<<<HC, 256>>>(I.ple_gv, l.plenc, I.ple_gvn, NE);
            k_ple_conv<<<blocks(HCD, 256), 256>>>(I.ple_gv, I.ple_gvn, I.ple_hist, l.pleconv, I.res);
            D("ple_res" + sfx, I.res, HCD);
        }
        hc_mix(l.hcan, l.hcadi, l.hcaup);
        D("hc_mixed" + sfx, I.mixed, NE);
        if (l.recr) {
            gemv(l.qkvz, I.mixed, I.qkvz);
            gemv(l.ba, I.mixed, I.ba);
            k_gdn_conv<<<blocks(GDN_QKV, 256), 256>>>(I.qkvz, I.conv_state[il], l.conv, I.conv_out);
            k_gdn_step<<<GDN_VH, GDN_D>>>(I.conv_out, I.ba, l.dt, l.a, I.S[il], I.gdn_o);
            k_gdn_norm<<<GDN_VH, GDN_D>>>(I.gdn_o, I.qkvz + GDN_QKV, l.snorm);
            gemv(l.sout, I.gdn_o, I.mout);
            D("linear_attn_out" + sfx, I.mout, NE);
        } else {
            gemv(l.wq, I.mixed, I.qg);
            gemv(l.wk, I.mixed, I.kk);
            gemv(l.wv, I.mixed, I.vv);
            k_rms_heads<<<AH, 256>>>(I.qg, 2 * AD, AD, l.qn);
            k_rms_heads<<<AKV, 256>>>(I.kk, AD, AD, l.kn);
            k_rope<<<AH, 32>>>(I.qg, 2 * AD, pos);
            k_rope<<<AKV, 32>>>(I.kk, AD, pos);
            if (I.opt.emulate_oracle) {
                k_round_f16<<<blocks(AKV * AD, 256), 256>>>(I.kk, AKV * AD);
                k_round_f16<<<blocks(AKV * AD, 256), 256>>>(I.vv, AKV * AD);
            }
            CK(cudaMemcpy(I.Kc[il] + (size_t)pos * AKV * AD, I.kk, AKV * AD * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(I.Vc[il] + (size_t)pos * AKV * AD, I.vv, AKV * AD * sizeof(float), cudaMemcpyDeviceToDevice));
            // indexer
            gemv(l.iq, I.mixed, I.iqb);
            gemv(l.ik, I.mixed, I.ikb);
            k_rms_heads<<<IH, 128>>>(I.iqb, ID, ID, l.iqn);
            k_rope<<<IH, 32>>>(I.iqb, ID, pos);
            CK(cudaMemcpy(I.raw_k[il] + (size_t)pos * ID, I.ikb, ID * sizeof(float), cudaMemcpyDeviceToDevice));
            if ((pos + 1) % IGROUP == 0) {
                const int g = pos / IGROUP;
                k_pool_key<<<1, ID>>>(I.raw_k[il] + (size_t)g * IGROUP * ID, l.ikn, g * IGROUP,
                                      I.pooled[il] + (size_t)g * ID);
            }
            const int n_tok = pos + 1, n_complete = n_tok / IGROUP;
            int n_sel = n_tok;
            const int32_t* selp = nullptr;
            if (n_complete > IBUDGET / IGROUP) {
                k_index_scores<<<blocks(n_complete, 8), 256>>>(I.iqb, I.pooled[il], n_complete, I.scores);
                std::vector<float> sc(n_complete);
                CK(cudaMemcpy(sc.data(), I.scores, n_complete * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<int> idx(n_complete);
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
                idx.resize(IBUDGET / IGROUP);
                std::sort(idx.begin(), idx.end());
                std::vector<int32_t> cells;
                for (int g : idx)
                    for (int c = 0; c < IGROUP; ++c) cells.push_back(g * IGROUP + c);
                for (int c = n_complete * IGROUP; c < n_tok; ++c) cells.push_back(c);
                CK(cudaMemcpy(I.sel, cells.data(), cells.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                n_sel = (int)cells.size();
                selp = I.sel;
            }
            k_attn<<<AH, 256, n_sel * sizeof(float)>>>(I.qg, I.Kc[il], I.Vc[il], selp, n_sel, I.attn);
            gemv(l.wo, I.attn, I.mout);
            D("attn_out" + sfx, I.mout, NE);
        }
        k_hc_combine<<<blocks(NE, 256), 256>>>(I.res, I.mout, I.loinj + LR);
        hc_mix(l.hcfn, l.hcfdi, l.hcfup);
        // MoE
        gemv(l.router, I.mixed, I.router);
        std::vector<float> rl(NEXP);
        CK(cudaMemcpy(rl.data(), I.router, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
        const float mx = *std::max_element(rl.begin(), rl.end());
        double z = 0;
        for (float& v : rl) {
            v = std::exp(v - mx);
            z += v;
        }
        for (float& v : rl) v = (float)(v / z);
        std::vector<int> id(NEXP);
        std::iota(id.begin(), id.end(), 0);
        std::partial_sort(id.begin(), id.begin() + NUSED, id.end(), [&](int a, int b) { return rl[a] > rl[b]; });
        float wsum = 0;
        for (int k = 0; k < NUSED; ++k) wsum += rl[id[k]];
        CK(cudaMemset(I.mout, 0, NE * sizeof(float)));
        for (int k = 0; k < NUSED; ++k) {
            const int e = id[k];
            I.routing[il * NUSED + k] = e;
            Mat g = l.ge, u = l.ue, d = l.de;
            g.d += (uint64_t)e * g.mat_bytes();
            u.d += (uint64_t)e * u.mat_bytes();
            d.d += (uint64_t)e * d.mat_bytes();
            gemv(g, I.mixed, I.eg);
            gemv(u, I.mixed, I.eu);
            k_swiglu<<<blocks(FF, 256), 256>>>(I.eg, I.eu, I.eh, FF);
            gemv(d, I.eh, I.ey);
            k_axpy<<<blocks(NE, 256), 256>>>(I.mout, I.ey, rl[e] / wsum, NE);
        }
        gemv(l.gs, I.mixed, I.eg);
        gemv(l.us, I.mixed, I.eu);
        k_swiglu<<<blocks(FF, 256), 256>>>(I.eg, I.eu, I.eh, FF);
        gemv(l.ds, I.eh, I.ey);
        gemv(l.gis, I.mixed, I.shg);
        k_axpy_dev<<<blocks(NE, 256), 256>>>(I.mout, I.ey, I.shg, NE);
        D("ffn_out" + sfx, I.mout, NE);
        k_hc_combine<<<blocks(NE, 256), 256>>>(I.res, I.mout, I.loinj + LR);
        D("l_last" + sfx, I.res, HCD);
    }
    // the final mixer (no inject) and the head
    k_rms_group<<<HC, 256>>>(I.res, I.ohn, I.xn, NE);
    gemv(I.ohd, I.xn, I.loinj);
    k_scale_silu<<<1, LR>>>(I.loinj, LR, 1.0f / HC);
    gemv(I.ohu, I.loinj, I.gate);
    k_hc_mixed<<<blocks(NE, 256), 256>>>(I.xn, I.gate, I.mixed);
    D("result_norm", I.mixed, NE);
    gemv(I.out, I.mixed, I.logits);
    CK(cudaMemcpy(logits_host, I.logits, I.out.n_out * sizeof(float), cudaMemcpyDeviceToHost));
}

}  // namespace q4
