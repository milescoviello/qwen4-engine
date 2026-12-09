#include <cuda_runtime.h>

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

template <Recur M>
__global__ void k_gdn_conv(const float* qkvz, float* state, const float* w, float* out, int T, const int* n_dev) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= QKV) return;
    if (M == Recur::Commit) T = *n_dev;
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

// eight blocks of one warp per value head; two lanes hold a column of S[i][j] (i: key dim), split by rows, in registers
// for the whole window, and write it back once
template <Recur M>
__global__ void __launch_bounds__(32)
    k_gdn_step(const float* conv, const float* ba, const float* dt, const float* a_neg, float* S_all, float* o_all,
               int T, const int* n_dev) {
    if (M == Recur::Commit) T = *n_dev;
    // a warp holds 16 columns of one head's state, each split over two lanes by rows (half 0: rows 0-63)
    constexpr int HR = HD / 2;
    const int h = blockIdx.x >> 3, lane = threadIdx.x, half = lane >> 4, j = 16 * (blockIdx.x & 7) + (lane & 15);
    const int kh = h % KH;
    __shared__ float q[HD], k[HD];
    float* S = S_all + (int64_t)h * HD * HD + (int64_t)half * HR * HD;
    float s[HR];
#pragma unroll
    for (int i = 0; i < HR; ++i) s[i] = S[i * HD + j];
    const float dth = dt[h], ah = a_neg[h];
    // the token's inputs, loaded one token ahead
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
    load(0);
    for (int t = 0; t < T; ++t) {
        float qs = 0.0f, ks = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            qs += qv[u] * qv[u];
            ks += kv[u] * kv[u];
        }
        const float qr = rsqrtf(warp_sum(qs) + EPS) * rsqrtf((float)HD), kr = rsqrtf(warp_sum(ks) + EPS);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            q[32 * u + lane] = qv[u] * qr;
            k[32 * u + lane] = kv[u] * kr;
        }
        __syncwarp();
        const float vt = v, beta = sigm(b0), al = b1 + dth;
        if (t + 1 < T) load(t + 1);
        const float decay = expf((al > 20.0f ? al : log1pf(expf(al))) * ah);
        const float* kh_ = k + half * HR;
        const float* qh = q + half * HR;
        float kvm[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < HR; ++i) {
            s[i] *= decay;
            kvm[i & 3] += s[i] * kh_[i];
        }
        float km = (kvm[0] + kvm[1]) + (kvm[2] + kvm[3]);
        km += __shfl_xor_sync(0xffffffffu, km, 16);
        const float delta = (vt - km) * beta;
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

__global__ void k_rope(float* x, int tok_stride, int head_stride, const int* pos_dev) {
    const int pos0 = *pos_dev;
    float* xh = x + (int64_t)blockIdx.y * tok_stride + (int64_t)blockIdx.x * head_stride;
    const int i = threadIdx.x;
    if (i >= NROT / 2) return;
    const float a = (float)(pos0 + (int)blockIdx.y) * powf(1.0e7f, -2.0f * (float)i / (float)NROT);
    const float c = cosf(a), s = sinf(a);
    const float x0 = xh[i], x1 = xh[i + NROT / 2];
    xh[i] = x0 * c - x1 * s;
    xh[i + NROT / 2] = x1 * c + x0 * s;
}

// one block per (head, token): scores over cells 0..pos0+t, softmax, weighted values, times sigmoid(gate)
// Attention over the cache in chunks of ACH cells: block (chunk, kv head) holds the chunk's K and V rows in shared
// memory and scores every query that reads that kv head (its AH / AKV q heads x the window's tokens, token t seeing
// cells <= pos + t); each warp keeps its queries' chunk max, sum and P V for the merge.
constexpr int ARGMAX_PARTS = 64;
constexpr int ACH = 32, ARS = AD + 1, ATG = 4;  // cells a chunk, padded row stride, tokens a block
__global__ void __launch_bounds__(256)
    k_attn_part(const float* __restrict__ qg, const float* __restrict__ Kc, const float* __restrict__ Vc,
                const int* pos_dev, int T, float* __restrict__ part) {
    extern __shared__ float kv[];  // K then V, ACH rows of ARS, then each warp's query
    float* qs = kv + 2 * ACH * ARS + (threadIdx.x >> 5) * AD;
    const int ch = blockIdx.x, kvh = blockIdx.y, c0 = ch * ACH, pos = *pos_dev, lane = threadIdx.x & 31;
    const int t0 = blockIdx.z * ATG, tn = min(T - t0, ATG), nq = (AH / AKV) * tn, n_all = pos + t0 + tn;
    float* pb = part + ((int64_t)ch * AKV + kvh) * (AH / AKV) * MAXQT * (AD + 2);
    if (tn <= 0 || c0 >= n_all) return;
    {
        // the chunk's K and V rows, every load in flight at once (16 float4 a thread)
        constexpr int PER = ACH * AD / 4 / 256;
        float4 kr[PER], vr[PER];
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int i = threadIdx.x + 256 * u, c = i / (AD / 4), d4 = i % (AD / 4);
            const bool in = c0 + c < n_all;
            const int64_t at = ((int64_t)(c0 + c) * AKV + kvh) * AD / 4 + d4;
            kr[u] = in ? reinterpret_cast<const float4*>(Kc)[at] : make_float4(0.f, 0.f, 0.f, 0.f);
            vr[u] = in ? reinterpret_cast<const float4*>(Vc)[at] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const int i = threadIdx.x + 256 * u, c = i / (AD / 4), d = 4 * (i % (AD / 4));
            float* k = kv + c * ARS + d;
            float* v = kv + (ACH + c) * ARS + d;
            k[0] = kr[u].x, k[1] = kr[u].y, k[2] = kr[u].z, k[3] = kr[u].w;
            v[0] = vr[u].x, v[1] = vr[u].y, v[2] = vr[u].z, v[3] = vr[u].w;
        }
    }
    __syncthreads();
    const float scale = rsqrtf((float)AD);
    for (int qi = threadIdx.x >> 5; qi < nq; qi += blockDim.x >> 5) {
        const int t = t0 + qi / (AH / AKV), h = kvh * (AH / AKV) + qi % (AH / AKV);
        const float* q = qg + (int64_t)t * AH * 2 * AD + h * 2 * AD;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < AD / 32; ++j) qs[lane + 32 * j] = q[lane + 32 * j];
        __syncwarp();
        float sc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < AD; ++d) sc += qs[d] * kv[lane * ARS + d];
        const bool vis = c0 + lane <= pos + t;
        sc = vis ? sc * scale : -INFINITY;
        float m = sc;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float p = vis ? __expf(sc - m) : 0.0f;
        const float l = warp_sum(p);
        float* out = pb + ((int64_t)(qi % (AH / AKV)) * MAXQT + t) * (AD + 2);
        float o[AD / 32];
#pragma unroll
        for (int j = 0; j < AD / 32; ++j) o[j] = 0.0f;
        for (int c = 0; c < ACH; ++c) {
            const float pc = __shfl_sync(0xffffffffu, p, c);
#pragma unroll
            for (int j = 0; j < AD / 32; ++j) o[j] = fmaf(pc, kv[(ACH + c) * ARS + lane + 32 * j], o[j]);
        }
        if (lane == 0) {
            out[0] = m;
            out[1] = l;
        }
#pragma unroll
        for (int j = 0; j < AD / 32; ++j) out[2 + lane + 32 * j] = o[j];
    }
}

// the chunks of a (token, q head) merged, times the head's gate: a block per (q head, token)
__global__ void k_attn_merge(const float* __restrict__ qg, const float* __restrict__ part, const int* pos_dev,
                             float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (AH / AKV), d = threadIdx.x;
    const int nch = (*pos_dev + t + 1 + ACH - 1) / ACH;
    auto at = [&](int ch) {
        return part +
               (((int64_t)ch * AKV + kvh) * (AH / AKV) * MAXQT + (int64_t)(h % (AH / AKV)) * MAXQT + t) * (AD + 2);
    };
    float M = -INFINITY;
    for (int ch = 0; ch < nch; ++ch) M = fmaxf(M, at(ch)[0]);
    float L = 0.0f, o = 0.0f;
    for (int ch = 0; ch < nch; ++ch) {
        const float* p = at(ch);
        const float w = p[0] == -INFINITY ? 0.0f : __expf(p[0] - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const float g = qg[(int64_t)t * AH * 2 * AD + h * 2 * AD + AD + d];
    out[(int64_t)t * AH * AD + h * AD + d] = o / L * sigm(g);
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

template <Recur M>
__global__ void k_ple_conv(const float* gv, const float* gvn, float* hist, const uint16_t* w, float* res, int T,
                           const int* n_dev) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    if (M == Recur::Commit) T = *n_dev;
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

// for each window token that completes a group of 4, the group's pooled key (block t of the grid)
__global__ void k_pool_keys(const float* raw_k, const float* w, const int* pos_dev, float* pooled) {
    const int p = *pos_dev + (int)blockIdx.x;
    if ((p + 1) % IGROUP != 0) return;
    const int g = p / IGROUP, pos0 = g * IGROUP;
    const float* raw4 = raw_k + (int64_t)g * IGROUP * ID;
    float* out = pooled + (int64_t)g * ID;
    const int j = threadIdx.x;
    __shared__ float v[ID];
    const float m = 0.25f * (raw4[j] + raw4[ID + j] + raw4[2 * ID + j] + raw4[3 * ID + j]);
    v[j] = m * rsqrtf(block_sum(m * m) / ID + EPS) * w[j];
    __syncthreads();
    float r = v[j];
    if (j < NROT) {
        const int i = j % (NROT / 2);
        const float a = (float)pos0 * powf(1.0e7f, -2.0f * (float)i / (float)NROT);
        const float c = cosf(a), s = sinf(a);
        r = j < NROT / 2 ? v[j] * c - v[j + NROT / 2] * s : v[j] * c + v[j - NROT / 2] * s;
    }
    out[j] = r;
}

// rows [pos, pos + T) of a cache of `width` floats per cell
__global__ void k_store_rows(const float* src, float* cache, int width, const int* pos_dev, int T) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * width) return;
    cache[(int64_t)*pos_dev * width + i] = src[i];
}

unsigned blocks(int64_t n, int t) {
    return (unsigned)((n + t - 1) / t);
}

}  // namespace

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
void op_gdn_conv(const float* qkvz, float* state, const float* w, float* out, int T, Recur m, const int* n_dev,
                 cudaStream_t st) {
    const unsigned g = blocks(QKV, 256);
    if (m == Recur::Step)
        k_gdn_conv<Recur::Step><<<g, 256, 0, st>>>(qkvz, state, w, out, T, n_dev);
    else if (m == Recur::Verify)
        k_gdn_conv<Recur::Verify><<<g, 256, 0, st>>>(qkvz, state, w, out, T, n_dev);
    else
        k_gdn_conv<Recur::Commit><<<g, 256, 0, st>>>(qkvz, state, w, out, T, n_dev);
    check("gdn_conv");
}
void op_gdn_step(const float* conv, const float* ba, const float* dt, const float* a_neg, float* S, float* o, int T,
                 Recur m, const int* n_dev, cudaStream_t st) {
    if (m == Recur::Step)
        k_gdn_step<Recur::Step><<<VH * 8, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, T, n_dev);
    else if (m == Recur::Verify)
        k_gdn_step<Recur::Verify><<<VH * 8, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, T, n_dev);
    else
        k_gdn_step<Recur::Commit><<<VH * 8, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, T, n_dev);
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
void op_rope(float* x, int tok_stride, int head_stride, int heads, const int* pos, int T, cudaStream_t st) {
    k_rope<<<dim3(heads, T), 32, 0, st>>>(x, tok_stride, head_stride, pos);
    check("rope");
}
uint64_t attn_part_floats(int max_cells) {
    return (uint64_t)((max_cells + ACH - 1) / ACH) * AKV * (AH / AKV) * MAXQT * (AD + 2);
}
void op_attention(const float* qg, const float* Kc, const float* Vc, const int* pos, int max_cells, int T, float* part,
                  float* out, cudaStream_t st) {
    if (T < 1 || T > MAXQT) throw std::runtime_error("op_attention: 1 to 16 tokens");
    constexpr size_t smem = (2 * ACH * ARS + 8 * AD) * sizeof(float);
    static const bool attr = [] {
        return cudaFuncSetAttribute(k_attn_part, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess;
    }();
    if (!attr) throw std::runtime_error("op_attention: cannot set the shared memory size");
    k_attn_part<<<dim3((max_cells + ACH - 1) / ACH, AKV, (T + ATG - 1) / ATG), 256, smem, st>>>(qg, Kc, Vc, pos, T,
                                                                                                part);
    k_attn_merge<<<dim3(AH, T), AD, 0, st>>>(qg, part, pos, out);
    check("attention");
}
void op_ple_gate(const float* keyn, const float* queryn, float* gate, int T, cudaStream_t st) {
    k_ple_gate<<<dim3(HC, T), 256, 0, st>>>(keyn, queryn, gate);
    check("ple_gate");
}
void op_ple_gated(const float* gate, const float* value, float* gv, int T, cudaStream_t st) {
    k_ple_gated<<<dim3(blocks(HCD, 256), T), 256, 0, st>>>(gate, value, gv);
    check("ple_gated");
}
void op_ple_conv(const float* gv, const float* gvn, float* hist, const uint16_t* w, float* res, int T, Recur m,
                 const int* n_dev, cudaStream_t st) {
    const unsigned g = blocks(HCD, 256);
    if (m == Recur::Step)
        k_ple_conv<Recur::Step><<<g, 256, 0, st>>>(gv, gvn, hist, w, res, T, n_dev);
    else if (m == Recur::Verify)
        k_ple_conv<Recur::Verify><<<g, 256, 0, st>>>(gv, gvn, hist, w, res, T, n_dev);
    else
        k_ple_conv<Recur::Commit><<<g, 256, 0, st>>>(gv, gvn, hist, w, res, T, n_dev);
    check("ple_conv");
}
void op_pool_keys(const float* raw_k, const float* w, const int* pos, int T, float* pooled, cudaStream_t st) {
    k_pool_keys<<<T, ID, 0, st>>>(raw_k, w, pos, pooled);
    check("pool_keys");
}
uint64_t argmax_scratch_floats(int rows) {
    return 2ull * rows * ARGMAX_PARTS;
}
void op_argmax(const float* x, int n, int rows, float* scratch, int32_t* out, cudaStream_t st) {
    float* pv = scratch;
    int* pi = reinterpret_cast<int*>(scratch + (size_t)rows * ARGMAX_PARTS);
    k_argmax<<<dim3(rows, ARGMAX_PARTS), 256, 0, st>>>(x, n, nullptr, nullptr, pv, pi, nullptr);
    k_argmax<<<dim3(rows, 1), 256, 0, st>>>(nullptr, ARGMAX_PARTS, pv, pi, nullptr, nullptr, out);
    check("argmax");
}
void op_store_rows(const float* src, float* cache, int width, const int* pos, int T, cudaStream_t st) {
    k_store_rows<<<blocks((int64_t)T * width, 256), 256, 0, st>>>(src, cache, width, pos, T);
    check("store_rows");
}

}  // namespace q4
