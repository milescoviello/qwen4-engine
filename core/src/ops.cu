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

__global__ void k_silu_scale(float* x, int n, int stride, float sc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[(int64_t)blockIdx.y * stride + i] = siluf(x[(int64_t)blockIdx.y * stride + i] * sc);
}

__global__ void k_hc_mixed(const float* xn, const float* gate, float* mixed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= NE) return;
    float a = 0.0f;
    for (int s = 0; s < HC; ++s) a += xn[(int64_t)t * HCD + s * NE + i] * sigm(gate[(int64_t)t * HCD + s * NE + i]);
    mixed[(int64_t)t * NE + i] = a * (1.0f / HC);
}

__global__ void k_hc_combine(float* res, const float* out, const float* inj, int inj_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= NE) return;
    const float o = out[(int64_t)t * NE + i];
    for (int s = 0; s < HC; ++s)
        res[(int64_t)t * HCD + s * NE + i] += 2.0f * sigm(inj[(int64_t)t * inj_stride + s] * (1.0f / HC)) * o;
}

__global__ void k_gdn_conv(const float* qkvz, float* state, const float* w, float* out, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= QKV) return;
    float x0 = state[c], x1 = state[QKV + c], x2 = state[2 * QKV + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float x3 = qkvz[(int64_t)t * QKVZ + c];
        out[(int64_t)t * QKV + c] = siluf(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    state[c] = x0;
    state[QKV + c] = x1;
    state[2 * QKV + c] = x2;
}

// four blocks of one warp per value head; lane j of block (h, part) holds column 32 part + j of S[i][j] (i: key
// dim) in registers for the whole window and writes it back once
__global__ void __launch_bounds__(32) k_gdn_step(const float* conv, const float* ba, const float* dt,
                                                 const float* a_neg, float* S_all, float* o_all, int T) {
    const int h = blockIdx.x >> 2, j = 32 * (blockIdx.x & 3) + threadIdx.x, lane = threadIdx.x, kh = h % KH;
    __shared__ float q[HD], k[HD];
    float* S = S_all + (int64_t)h * HD * HD;
    float s[HD];
#pragma unroll
    for (int i = 0; i < HD; ++i) s[i] = S[i * HD + j];
    const float dth = dt[h], ah = a_neg[h];
    for (int t = 0; t < T; ++t) {
        const float* cv = conv + (int64_t)t * QKV;
        float qv[4], kv[4], qs = 0.0f, ks = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            qv[u] = cv[kh * HD + 32 * u + lane];
            kv[u] = cv[KH * HD + kh * HD + 32 * u + lane];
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
        const float v = cv[2 * KH * HD + h * HD + j];
        const float beta = sigm(ba[(int64_t)t * 2 * VH + h]);
        const float al = ba[(int64_t)t * 2 * VH + VH + h] + dth;
        const float decay = expf((al > 20.0f ? al : log1pf(expf(al))) * ah);
        float kvm = 0.0f;
#pragma unroll
        for (int i = 0; i < HD; ++i) {
            s[i] *= decay;
            kvm += s[i] * k[i];
        }
        const float delta = (v - kvm) * beta;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < HD; ++i) {
            s[i] += k[i] * delta;
            o += s[i] * q[i];
        }
        o_all[(int64_t)t * VH * HD + h * HD + j] = o;
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < HD; ++i) S[i * HD + j] = s[i];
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
__global__ void k_attention(const float* qg, const float* Kc, const float* Vc, const int* pos_dev, float* out) {
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (AH / AKV), n = *pos_dev + t + 1;
    const float* q = qg + (int64_t)t * AH * 2 * AD + h * 2 * AD;
    extern __shared__ float sc[];
    const float scale = rsqrtf((float)AD);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float* kk = Kc + ((int64_t)c * AKV + kvh) * AD;
        float a = 0.0f;
        for (int d = 0; d < AD; ++d) a += q[d] * kk[d];
        sc[c] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int c = threadIdx.x; c < n; c += blockDim.x) m = fmaxf(m, sc[c]);
    __shared__ float red[32];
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
    for (int c = threadIdx.x; c < n; c += blockDim.x) s += (sc[c] = expf(sc[c] - m));
    const float inv = 1.0f / block_sum(s);
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        float a = 0.0f;
        for (int c = 0; c < n; ++c) a += sc[c] * Vc[((int64_t)c * AKV + kvh) * AD + d];
        out[(int64_t)t * AH * AD + h * AD + d] = a * inv * sigm(q[AD + d]);
    }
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

__global__ void k_ple_conv(const float* gv, const float* gvn, float* hist, const uint16_t* w, float* res, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float x[9];
    for (int i = 0; i < 9; ++i) x[i] = hist[(int64_t)i * HCD + c];
    const float w0 = bf16f(w[c * 4]), w1 = bf16f(w[c * 4 + 1]), w2 = bf16f(w[c * 4 + 2]), w3 = bf16f(w[c * 4 + 3]);
    for (int t = 0; t < T; ++t) {
        const float cur = gvn[(int64_t)t * HCD + c];
        const float a = w0 * x[0] + w1 * x[3] + w2 * x[6] + w3 * cur;
        res[(int64_t)t * HCD + c] += gv[(int64_t)t * HCD + c] + siluf(a);
        for (int i = 0; i < 8; ++i) x[i] = x[i + 1];
        x[8] = cur;
    }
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
void op_silu_scale(float* x, int n, int stride, float sc, int T, cudaStream_t st) {
    k_silu_scale<<<dim3(blocks(n, 256), T), 256, 0, st>>>(x, n, stride, sc);
    check("silu_scale");
}
void op_hc_mixed(const float* xn, const float* gate, float* mixed, int T, cudaStream_t st) {
    k_hc_mixed<<<dim3(blocks(NE, 256), T), 256, 0, st>>>(xn, gate, mixed);
    check("hc_mixed");
}
void op_hc_combine(float* res, const float* out, const float* inj, int inj_stride, int T, cudaStream_t st) {
    k_hc_combine<<<dim3(blocks(NE, 256), T), 256, 0, st>>>(res, out, inj, inj_stride);
    check("hc_combine");
}
void op_gdn_conv(const float* qkvz, float* state, const float* w, float* out, int T, cudaStream_t st) {
    k_gdn_conv<<<blocks(QKV, 256), 256, 0, st>>>(qkvz, state, w, out, T);
    check("gdn_conv");
}
void op_gdn_step(const float* conv, const float* ba, const float* dt, const float* a_neg, float* S, float* o, int T,
                 cudaStream_t st) {
    k_gdn_step<<<VH * 4, 32, 0, st>>>(conv, ba, dt, a_neg, S, o, T);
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
void op_attention(const float* qg, const float* Kc, const float* Vc, const int* pos, int max_cells, int T, float* out,
                  cudaStream_t st) {
    const size_t smem = (size_t)max_cells * sizeof(float);
    if (smem > 96 * 1024) throw std::runtime_error("op_attention: context past the dense-attention limit");
    if (smem > 48 * 1024) cudaFuncSetAttribute(k_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    k_attention<<<dim3(AH, T), 256, smem, st>>>(qg, Kc, Vc, pos, out);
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
void op_ple_conv(const float* gv, const float* gvn, float* hist, const uint16_t* w, float* res, int T,
                 cudaStream_t st) {
    k_ple_conv<<<blocks(HCD, 256), 256, 0, st>>>(gv, gvn, hist, w, res, T);
    check("ple_conv");
}
void op_pool_keys(const float* raw_k, const float* w, const int* pos, int T, float* pooled, cudaStream_t st) {
    k_pool_keys<<<T, ID, 0, st>>>(raw_k, w, pos, pooled);
    check("pool_keys");
}
void op_store_rows(const float* src, float* cache, int width, const int* pos, int T, cudaStream_t st) {
    k_store_rows<<<blocks((int64_t)T * width, 256), 256, 0, st>>>(src, cache, width, pos, T);
    check("store_rows");
}

}  // namespace q4
