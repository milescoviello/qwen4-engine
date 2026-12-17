#include <cuda_runtime.h>

#include <climits>
#include <stdexcept>
#include <string>

#include "ops.cuh"
#include "quant.cuh"

namespace q4 {
namespace {

using namespace geo;
constexpr float EPS = 1e-6f;

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ops ") + w + ": " + cudaGetErrorString(e));
}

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
    v = (int)threadIdx.x < (int)((blockDim.x + 31) >> 5) ? s[threadIdx.x] : 0.0f;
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
__device__ __forceinline__ float bf16f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__global__ void k_embed(const uint8_t* E, int type, uint64_t rb, const int32_t* tokens, float* res) {
    const int t = blockIdx.y;
    const uint8_t* row = E + (uint64_t)tokens[t] * rb;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NE; i += gridDim.x * blockDim.x) {
        const float v = q4_elem(type, row, i);
        for (int s = 0; s < HC; ++s) res[(int64_t)t * HCD + s * NE + i] = v;
    }
}

// one warp per (token, group): n values as float4, a warp reduction
__global__ void k_rms_group(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n,
                            int groups, int rows) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int g = r % groups;
    const float4* x4 = reinterpret_cast<const float4*>(x + (int64_t)r * n);
    const float4* w4 = reinterpret_cast<const float4*>(w + (int64_t)g * n);
    float4* y4 = reinterpret_cast<float4*>(y + (int64_t)r * n);
    float ss = 0.0f;
    for (int i = lane; i < n / 4; i += 32) {
        const float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float rs = rsqrtf(warp_sum(ss) / (float)n + EPS);
    for (int i = lane; i < n / 4; i += 32) {
        const float4 v = x4[i], q = w4[i];
        y4[i] = make_float4(v.x * rs * q.x, v.y * rs * q.y, v.z * rs * q.z, v.w * rs * q.w);
    }
}

__global__ void k_hc_combine(float* res, const float* out, const float* inj, int inj_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= NE) return;
    const float o = out[(int64_t)t * NE + i];
    for (int s = 0; s < HC; ++s)
        res[(int64_t)t * HCD + s * NE + i] += 2.0f * sigm(inj[(int64_t)t * inj_stride + s] * (1.0f / HC)) * o;
}

// session blockIdx.y over its rows
template <Recur M>
__global__ void k_gdn_conv(const float* qkvz, SlotPtrs states, const float* w, float* out, const StepRows* R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, sl = blockIdx.y;
    const int T = M == Recur::Commit ? R->n[sl] : R->T[sl], r0 = R->r0[sl];
    if (c >= QKV || T == 0) return;
    float* state = states.p[sl];
    qkvz += (int64_t)r0 * QKVZ;
    if (M != Recur::Commit) out += (int64_t)r0 * QKV;
    float x0 = state[c], x1 = state[QKV + c], x2 = state[2 * QKV + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float x3 = qkvz[(int64_t)t * QKVZ + c];
        if (M != Recur::Commit) out[(int64_t)t * QKV + c] = siluf(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    if (M != Recur::Verify) {
        state[c] = x0;
        state[QKV + c] = x1;
        state[2 * QKV + c] = x2;
    }
}

// a prompt chunk's conv, token-parallel: thread (channel, run of CT tokens) of session blockIdx.z from the inputs
// before its run (the state's before the first), the same sums as k_gdn_conv's; k_gdn_conv_keep writes the state after
constexpr int CT = 16;
__global__ void k_gdn_conv_tok(const float* qkvz, SlotPtrs states, const float* w, float* out, const StepRows* R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, sl = blockIdx.z, T = R->T[sl], t0 = blockIdx.y * CT;
    if (c >= QKV || t0 >= T) return;
    const float* state = states.p[sl];
    qkvz += (int64_t)R->r0[sl] * QKVZ;
    out += (int64_t)R->r0[sl] * QKV;
    auto in = [&](int t) { return t >= 0 ? qkvz[(int64_t)t * QKVZ + c] : state[(3 + t) * QKV + c]; };
    float x0 = in(t0 - 3), x1 = in(t0 - 2), x2 = in(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = t0; t < min(t0 + CT, T); ++t) {
        const float x3 = qkvz[(int64_t)t * QKVZ + c];
        out[(int64_t)t * QKV + c] = siluf(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}
// the state after k_gdn_conv_tok: the last 3 of the session's previous state followed by its T inputs
__global__ void k_gdn_conv_keep(const float* qkvz, SlotPtrs states, const StepRows* R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, sl = blockIdx.y, T = R->T[sl];
    if (c >= QKV || T == 0) return;
    float* state = states.p[sl];
    qkvz += (int64_t)R->r0[sl] * QKVZ;
    float x[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = T + k;  // of the state's 3 then the inputs
        x[k] = i < 3 ? state[i * QKV + c] : qkvz[(int64_t)(i - 3) * QKVZ + c];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) state[k * QKV + c] = x[k];
}

// eight blocks of one warp per value head and session (blockIdx.y); two lanes hold a column of S[i][j] (i: key dim),
// split by rows, in registers for the whole window, and write it back once. The next token's normalized q and k (to
// the other of two shared buffers), gates and value are made while the current one updates the state.
template <Recur M>
__global__ void __launch_bounds__(32) k_gdn_step(const float* conv, const float* ba, const float* dt,
                                                 const float* a_neg, SlotPtrs states, float* o_all, const StepRows* R) {
    const int sl = blockIdx.y, T = M == Recur::Commit ? R->n[sl] : R->T[sl], r0 = R->r0[sl];
    if (T == 0) return;
    float* S_all = states.p[sl];
    conv += (int64_t)r0 * QKV;
    ba += (int64_t)r0 * 2 * VH;
    if (M != Recur::Commit) o_all += (int64_t)r0 * VH * HD;
    // a warp holds 16 columns of one head's state, each split over two lanes by rows (half 0: rows 0-63)
    constexpr int HR = HD / 2;
    const int h = blockIdx.x >> 3, lane = threadIdx.x, half = lane >> 4, j = 16 * (blockIdx.x & 7) + (lane & 15);
    const int kh = h % KH;
    __shared__ float q[2][HD], k[2][HD];
    float* S = S_all + (int64_t)h * HD * HD + (int64_t)half * HR * HD;
    float s[HR];
#pragma unroll
    for (int i = 0; i < HR; ++i) s[i] = S[i * HD + j];
    const float dth = dt[h], ah = a_neg[h];
    // a token's inputs, loaded one token ahead
    float qv[4], kv[4], v, b0, b1;
    auto load = [&](int t) {
        const float* cv = conv + (int64_t)t * QKV;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            qv[u] = cv[kh * HD + 32 * u + lane];
            kv[u] = cv[KH * HD + kh * HD + 32 * u + lane];
        }
        v = cv[2 * KH * HD + h * HD + j];
        b0 = ba[(int64_t)t * 2 * VH + h];
        b1 = ba[(int64_t)t * 2 * VH + VH + h];
    };
    // the loaded token's normalized q and k into buffer b, its value, beta and decay
    auto prep = [&](int b, float& vt, float& beta, float& decay) {
        float qs = 0.0f, ks = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            qs += qv[u] * qv[u];
            ks += kv[u] * kv[u];
        }
        const float qr = rsqrtf(warp_sum(qs) + EPS) * rsqrtf((float)HD), kr = rsqrtf(warp_sum(ks) + EPS);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            q[b][32 * u + lane] = qv[u] * qr;
            k[b][32 * u + lane] = kv[u] * kr;
        }
        vt = v, beta = sigm(b0);
        const float al = b1 + dth;
        decay = expf((al > 20.0f ? al : log1pf(expf(al))) * ah);
    };
    float vt, beta, decay;
    load(0);
    prep(0, vt, beta, decay);
    __syncwarp();
    for (int t = 0; t < T; ++t) {
        load(min(t + 1, T - 1));  // past the last token: a repeat, prepared into the unused buffer
        const float* kh_ = k[t & 1] + half * HR;
        const float* qh = q[t & 1] + half * HR;
        float kvm[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < HR; ++i) {
            s[i] *= decay;
            kvm[i & 3] += s[i] * kh_[i];
        }
        float km = (kvm[0] + kvm[1]) + (kvm[2] + kvm[3]);
        km += __shfl_xor_sync(0xffffffffu, km, 16);
        const float delta = (vt - km) * beta;
        float nv, nbeta, ndecay;
        prep((t + 1) & 1, nv, nbeta, ndecay);
        float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < HR; ++i) {
            s[i] += kh_[i] * delta;
            if (M != Recur::Commit) o[i & 3] += s[i] * qh[i];
        }
        if (M != Recur::Commit) {
            float om = (o[0] + o[1]) + (o[2] + o[3]);
            om += __shfl_xor_sync(0xffffffffu, om, 16);
            if (half == 0) o_all[(int64_t)t * VH * HD + h * HD + j] = om;
        }
        vt = nv, beta = nbeta, decay = ndecay;
        __syncwarp();
    }
    if (M != Recur::Verify)
#pragma unroll
        for (int i = 0; i < HR; ++i) S[i * HD + j] = s[i];
}

__global__ void k_gdn_norm(float* o, const float* qkvz, const float* w) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int64_t i = (int64_t)t * VH * HD + h * HD + j;
    const float v = o[i];
    const float ss = block_sum(v * v);
    o[i] = v * rsqrtf(ss / HD + EPS) * w[j] * sigm(qkvz[(int64_t)t * QKVZ + QKV + h * HD + j]);
}

__global__ void k_rms_heads(float* x, int tok_stride, int head_stride, int n, const float* w) {
    float* xh = x + (int64_t)blockIdx.y * tok_stride + (int64_t)blockIdx.x * head_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xh[i] * xh[i];
    const float r = rsqrtf(block_sum(ss) / (float)n + EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xh[i] = xh[i] * r * w[i];
}

__global__ void k_rope(float* x, int tok_stride, int head_stride, const StepRows* R) {
    float* xh = x + (int64_t)blockIdx.y * tok_stride + (int64_t)blockIdx.x * head_stride;
    const int i = threadIdx.x;
    if (i >= NROT / 2) return;
    int p, sl;
    row_of(R, blockIdx.y, p, sl);
    const float a = (float)p * powf(1.0e7f, -2.0f * (float)i / (float)NROT);
    const float c = cosf(a), s = sinf(a);
    const float x0 = xh[i], x1 = xh[i + NROT / 2];
    xh[i] = x0 * c - x1 * s;
    xh[i + NROT / 2] = x1 * c + x0 * s;
}

// row h of token t (as stored: Q5_0, Q8_0 or BF16) into e[t][h * 128, +128)
__global__ void k_ple_rows(const uint8_t* raw, uint64_t rb, int type, float* e) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    e[(int64_t)t * NE + h * (NE / 16) + j] = q4_elem(type, raw + ((int64_t)t * 16 + h) * rb, j);
}

__global__ void k_ple_gate(const float* keyn, const float* queryn, float* gate) {
    const int s = blockIdx.x, t = blockIdx.y;
    const int64_t b = (int64_t)t * HCD + s * NE;
    float a = 0.0f;
    for (int i = threadIdx.x; i < NE; i += blockDim.x) a += keyn[b + i] * queryn[b + i];
    a = block_sum(a) * rsqrtf((float)NE);
    if (threadIdx.x == 0)
        gate[t * HC + s] = sqrtf(fmaxf(fabsf(a), 1e-6f)) * (a > 0.0f ? 1.0f : a < 0.0f ? -1.0f : 0.0f);
}

__global__ void k_ple_gated(const float* gate, const float* value, float* gv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= HCD) return;
    gv[(int64_t)t * HCD + i] = sigm(gate[t * HC + i / NE]) * value[(int64_t)t * NE + i % NE];
}

// session blockIdx.y over its rows
template <Recur M>
__global__ void k_ple_conv(const float* gv, const float* gvn, SlotPtrs hists, const uint16_t* w, float* res,
                           const StepRows* R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, sl = blockIdx.y;
    const int T = M == Recur::Commit ? R->n[sl] : R->T[sl], r0 = R->r0[sl];
    if (c >= HCD || T == 0) return;
    float* hist = hists.p[sl];
    gvn += (int64_t)r0 * HCD;
    if (M != Recur::Commit) gv += (int64_t)r0 * HCD, res += (int64_t)r0 * HCD;
    float x[9];
    for (int i = 0; i < 9; ++i) x[i] = hist[(int64_t)i * HCD + c];
    const float w0 = bf16f(w[c * 4]), w1 = bf16f(w[c * 4 + 1]), w2 = bf16f(w[c * 4 + 2]), w3 = bf16f(w[c * 4 + 3]);
    for (int t = 0; t < T; ++t) {
        const float cur = gvn[(int64_t)t * HCD + c];
        const float a = w0 * x[0] + w1 * x[3] + w2 * x[6] + w3 * cur;
        if (M != Recur::Commit) res[(int64_t)t * HCD + c] += gv[(int64_t)t * HCD + c] + siluf(a);
        for (int i = 0; i < 8; ++i) x[i] = x[i + 1];
        x[8] = cur;
    }
    if (M != Recur::Verify)
        for (int i = 0; i < 9; ++i) hist[(int64_t)i * HCD + c] = x[i];
}

unsigned blocks(int64_t n, int t) {
    return (unsigned)((n + t - 1) / t);
}

}  // namespace

constexpr int ARGMAX_PARTS = 64;
// The largest of each row's part (ties to the lower index): block (row, part) of gridDim.y parts writes (value,
// index) to part[row][part]; with parts == 1 and pv / pi given, it reduces those instead and writes the index to out.
__global__ void __launch_bounds__(256)
    k_argmax(const float* x, int n, const float* pv, const int* pi, float* qv, int* qi, int32_t* out) {
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int row = blockIdx.x, part = blockIdx.y, parts = gridDim.y;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (pv != nullptr) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = pv[(int64_t)row * n + i];
            const int j = pi[(int64_t)row * n + i];
            if (v > bv || (v == bv && j < bi)) {
                bv = v;
                bi = j;
            }
        }
    } else {
        const int64_t len = (n + parts - 1) / parts, lo = part * len, hi = min((int64_t)n, lo + len);
        const float* r = x + (int64_t)row * n;
        for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x)
            if (r[i] > bv) {
                bv = r[i];
                bi = (int)i;
            }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, bv, o);
        const int j = __shfl_xor_sync(0xffffffffu, bi, o);
        if (v > bv || (v == bv && j < bi)) {
            bv = v;
            bi = j;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        wv[threadIdx.x >> 5] = bv;
        wi[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w)
        if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) {
            bv = wv[w];
            bi = wi[w];
        }
    if (pv != nullptr)
        out[row] = bi;
    else {
        qv[row * parts + part] = bv;
        qi[row * parts + part] = bi;
    }
}

void op_embed(const uint8_t* E, int type, uint64_t rb, const int32_t* tokens, int T, float* res, cudaStream_t st) {
    k_embed<<<dim3(8, T), 256, 0, st>>>(E, type, rb, tokens, res);
    check("embed");
}
void op_rms_group(const float* x, const float* w, float* y, int n, int groups, int T, cudaStream_t st) {
    if (n % 4 != 0) throw std::runtime_error("op_rms_group: n must be a multiple of 4");
    const int rows = groups * T;
    k_rms_group<<<(rows + 7) / 8, 256, 0, st>>>(x, w, y, n, groups, rows);
    check("rms_group");
}
void op_hc_combine(float* res, const float* out, const float* inj, int inj_stride, int T, cudaStream_t st) {
    k_hc_combine<<<dim3(blocks(NE, 256), T), 256, 0, st>>>(res, out, inj, inj_stride);
    check("hc_combine");
}
void op_gdn_conv(const float* qkvz, SlotPtrs state, const float* w, float* out, Recur m, const StepRows* rows,
                 int slots, cudaStream_t st) {
    const dim3 g(blocks(QKV, 256), slots);
    if (m == Recur::Step)
        k_gdn_conv<Recur::Step><<<g, 256, 0, st>>>(qkvz, state, w, out, rows);
    else if (m == Recur::Verify)
        k_gdn_conv<Recur::Verify><<<g, 256, 0, st>>>(qkvz, state, w, out, rows);
    else
        k_gdn_conv<Recur::Commit><<<g, 256, 0, st>>>(qkvz, state, w, out, rows);
    check("gdn_conv");
}
void op_gdn_conv_chunk(const float* qkvz, SlotPtrs state, const float* w, float* out, const StepRows* rows, int T,
                       int slots, cudaStream_t st) {
    k_gdn_conv_tok<<<dim3(blocks(QKV, 256), blocks(T, CT), slots), 256, 0, st>>>(qkvz, state, w, out, rows);
    k_gdn_conv_keep<<<dim3(blocks(QKV, 256), slots), 256, 0, st>>>(qkvz, state, rows);
    check("gdn_conv_chunk");
}
void op_gdn_step(const float* conv, const float* ba, const float* dt, const float* a_neg, SlotPtrs S, float* o, Recur m,
                 const StepRows* rows, int slots, cudaStream_t st) {
    const dim3 g(VH * 8, slots);
    if (m == Recur::Step)
        k_gdn_step<Recur::Step><<<g, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, rows);
    else if (m == Recur::Verify)
        k_gdn_step<Recur::Verify><<<g, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, rows);
    else
        k_gdn_step<Recur::Commit><<<g, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, rows);
    check("gdn_step");
}
void op_gdn_norm(float* o, const float* qkvz, const float* w, int T, cudaStream_t st) {
    k_gdn_norm<<<dim3(VH, T), HD, 0, st>>>(o, qkvz, w);
    check("gdn_norm");
}
void op_rms_heads(float* x, int tok_stride, int head_stride, int n, int heads, const float* w, int T, cudaStream_t st) {
    k_rms_heads<<<dim3(heads, T), 128, 0, st>>>(x, tok_stride, head_stride, n, w);
    check("rms_heads");
}
void op_rope(float* x, int tok_stride, int head_stride, int heads, const StepRows* rows, int T, cudaStream_t st) {
    k_rope<<<dim3(heads, T), 32, 0, st>>>(x, tok_stride, head_stride, rows);
    check("rope");
}
void op_ple_rows(const uint8_t* raw, uint64_t row_bytes, int type, int T, float* e, cudaStream_t st) {
    k_ple_rows<<<dim3(16, T), NE / 16, 0, st>>>(raw, row_bytes, type, e);
    check("ple_rows");
}
void op_ple_gate(const float* keyn, const float* queryn, float* gate, int T, cudaStream_t st) {
    k_ple_gate<<<dim3(HC, T), 256, 0, st>>>(keyn, queryn, gate);
    check("ple_gate");
}
void op_ple_gated(const float* gate, const float* value, float* gv, int T, cudaStream_t st) {
    k_ple_gated<<<dim3(blocks(HCD, 256), T), 256, 0, st>>>(gate, value, gv);
    check("ple_gated");
}
void op_ple_conv(const float* gv, const float* gvn, SlotPtrs hist, const uint16_t* w, float* res, Recur m,
                 const StepRows* rows, int slots, cudaStream_t st) {
    const dim3 g(blocks(HCD, 256), slots);
    if (m == Recur::Step)
        k_ple_conv<Recur::Step><<<g, 256, 0, st>>>(gv, gvn, hist, w, res, rows);
    else if (m == Recur::Verify)
        k_ple_conv<Recur::Verify><<<g, 256, 0, st>>>(gv, gvn, hist, w, res, rows);
    else
        k_ple_conv<Recur::Commit><<<g, 256, 0, st>>>(gv, gvn, hist, w, res, rows);
    check("ple_conv");
}
uint64_t argmax_scratch_floats(int rows) {
    return 2ull * rows * ARGMAX_PARTS;
}
constexpr int TOPN = 32;
__device__ __forceinline__ bool tbetter(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}
// x into the sorted list (best first), the last one dropped
template <int P>
__device__ __forceinline__ void tinsert(float (&v)[P], int (&ix)[P], float x, int xi) {
#pragma unroll
    for (int j = 0; j < P; ++j)
        if (tbetter(x, xi, v[j], ix[j])) {
            const float tv = v[j];
            const int ti = ix[j];
            v[j] = x, ix[j] = xi, x = tv, xi = ti;
        }
}
// The TOPN best of a warp's sorted per-lane lists into ov, oi: TOPN times the warp's best head, which its lane drops
template <int P>
__device__ __forceinline__ void warp_topn(float (&v)[P], int (&ix)[P], int lane, float* ov, int* oi) {
    for (int k = 0; k < TOPN; ++k) {
        float bv = v[0];
        int bi = ix[0], bl = lane;
        for (int o = 16; o > 0; o >>= 1) {
            const float xv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int xi = __shfl_xor_sync(0xffffffffu, bi, o), xl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (tbetter(xv, xi, bv, bi)) bv = xv, bi = xi, bl = xl;
        }
        if (lane == 0) ov[k] = bv, oi[k] = bi;
        if (lane == bl) {
#pragma unroll
            for (int j = 0; j + 1 < P; ++j) v[j] = v[j + 1], ix[j] = ix[j + 1];
            v[P - 1] = -INFINITY, ix[P - 1] = INT_MAX;
        }
    }
}
// The TOPN largest of each row's part (ties to the lower index): block (row, part) of gridDim.y parts, at most
// 256 x TOPK_PER values; each thread sorts its own, each warp takes its TOPN best, warp 0 the block's from the warps'
// lists; (value, index) to part[row][part][TOPN]. With pv / pi given it takes those lists instead (gridDim.y 1).
constexpr int TOPK_PER = 16;
__global__ void __launch_bounds__(256)
    k_topn(const float* __restrict__ x, int n, const float* __restrict__ pv, const int* __restrict__ pi,
           float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float cv[8 * TOPN];
    __shared__ int ci[8 * TOPN];
    const int row = blockIdx.x, part = blockIdx.y, parts = gridDim.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float lv[TOPK_PER];
    int li[TOPK_PER];
#pragma unroll
    for (int j = 0; j < TOPK_PER; ++j) lv[j] = -INFINITY, li[j] = INT_MAX;
    if (pv == nullptr) {
        const int64_t per = (n + parts - 1) / parts, b = (int64_t)part * per, e = min((int64_t)n, b + per);
#pragma unroll
        for (int u = 0; u < TOPK_PER; ++u) {
            const int64_t i = b + t + 256 * u;
            if (i < e) tinsert(lv, li, x[(int64_t)row * n + i], (int)i);
        }
    } else {
#pragma unroll
        for (int u = 0; u < TOPK_PER; ++u) {
            const int i = t + 256 * u;
            if (i < n) tinsert(lv, li, pv[(int64_t)row * n + i], pi[(int64_t)row * n + i]);
        }
    }
    warp_topn(lv, li, lane, cv + w * TOPN, ci + w * TOPN);
    __syncthreads();
    if (w != 0) return;
    float bv[8];
    int bi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) bv[j] = -INFINITY, bi[j] = INT_MAX;
#pragma unroll
    for (int u = 0; u < 8; ++u) tinsert(bv, bi, cv[lane + 32 * u], ci[lane + 32 * u]);
    const int64_t o = ((int64_t)row * parts + part) * TOPN;
    warp_topn(bv, bi, lane, ov + o, oi + o);
}

uint64_t topn_scratch_floats(int rows) {
    return 2ull * rows * ARGMAX_PARTS * TOPN;
}
void op_topn(const float* x, int n, int rows, float* scratch, float* vals, int32_t* ids, cudaStream_t st) {
    float* pv = scratch;
    int* pi = reinterpret_cast<int*>(scratch + (size_t)rows * ARGMAX_PARTS * TOPN);
    static_assert(ARGMAX_PARTS * TOPN <= 256 * TOPK_PER, "op_topn: the merge holds every part's list");
    if ((n + ARGMAX_PARTS - 1) / ARGMAX_PARTS > 256 * TOPK_PER) throw std::runtime_error("op_topn: rows too long");
    k_topn<<<dim3(rows, ARGMAX_PARTS), 256, 0, st>>>(x, n, nullptr, nullptr, pv, pi);
    k_topn<<<dim3(rows, 1), 256, 0, st>>>(nullptr, ARGMAX_PARTS * TOPN, pv, pi, vals, ids);
    check("topn");
}
void op_argmax(const float* x, int n, int rows, float* scratch, int32_t* out, cudaStream_t st) {
    float* pv = scratch;
    int* pi = reinterpret_cast<int*>(scratch + (size_t)rows * ARGMAX_PARTS);
    k_argmax<<<dim3(rows, ARGMAX_PARTS), 256, 0, st>>>(x, n, nullptr, nullptr, pv, pi, nullptr);
    k_argmax<<<dim3(rows, 1), 256, 0, st>>>(nullptr, ARGMAX_PARTS, pv, pi, nullptr, nullptr, out);
    check("argmax");
}

}  // namespace q4
