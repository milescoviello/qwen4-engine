#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include "mg/kern.cuh"

namespace mg {
namespace {

using namespace geo;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mg ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// the sum of v over the block (blockDim.x a multiple of 32, at most 1024)
__device__ float block_sum(float v) {
    __shared__ float part[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) part[w] = v;
    __syncthreads();
    float s = l < nw ? part[l] : 0.0f;
    return warp_sum(s);
}

constexpr int kNormThreads = 256, kPer = (NE + kNormThreads - 1) / kNormThreads;

__global__ void __launch_bounds__(kNormThreads)
    k_embed_q8(const uint8_t* __restrict__ raw, int64_t row_bytes, float* __restrict__ x) {
    const uint8_t* r = raw + blockIdx.x * row_bytes;
    float v[kPer];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = threadIdx.x + j * kNormThreads;
        v[j] = 0.0f;
        if (i < NE) {
            const uint8_t* b = r + (i / 32) * 34;
            v[j] = __half2float(*reinterpret_cast<const __half*>(b)) * (float)(int8_t)b[2 + i % 32];
        }
        ss += v[j] * v[j];
    }
    const float s = rsqrtf(block_sum(ss) / NE + EPS);
    float* y = x + (int64_t)blockIdx.x * NE;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = threadIdx.x + j * kNormThreads;
        if (i < NE) y[i] = v[j] * s;
    }
}

__global__ void __launch_bounds__(kNormThreads)
    k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    const float* r = x + (int64_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x * 4; i < n; i += kNormThreads * 4) {
        const float4 a = *reinterpret_cast<const float4*>(r + i);
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    const float s = rsqrtf(block_sum(ss) / n + eps);
    float* o = y + (int64_t)blockIdx.x * n;
    for (int i = threadIdx.x * 4; i < n; i += kNormThreads * 4) {
        const float4 a = *reinterpret_cast<const float4*>(r + i), b = *reinterpret_cast<const float4*>(w + i);
        *reinterpret_cast<float4*>(o + i) = make_float4(a.x * s * b.x, a.y * s * b.y, a.z * s * b.z, a.w * s * b.w);
    }
}

__global__ void __launch_bounds__(kNormThreads)
    k_post_add(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, int n, float eps) {
    const float* r = y + (int64_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x * 4; i < n; i += kNormThreads * 4) {
        const float4 a = *reinterpret_cast<const float4*>(r + i);
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    const float s = rsqrtf(block_sum(ss) / n + eps);
    float* o = x + (int64_t)blockIdx.x * n;
    for (int i = threadIdx.x * 4; i < n; i += kNormThreads * 4) {
        const float4 a = *reinterpret_cast<const float4*>(r + i), b = *reinterpret_cast<const float4*>(w + i);
        float4 c = *reinterpret_cast<float4*>(o + i);
        c.x += a.x * s * b.x, c.y += a.y * s * b.y, c.z += a.z * s * b.z, c.w += a.w * s * b.w;
        *reinterpret_cast<float4*>(o + i) = c;
    }
}

// one warp a head, a lane its dims 4l .. 4l + 3 (two rope pairs); heads 0..QH-1 q, then KVH k, then KVH v
constexpr int kPrepHeads = QH + 2 * KVH;

__global__ void __launch_bounds__(128)
    k_qkv_prep(const float* __restrict__ qkg, const float* __restrict__ v, const float* __restrict__ qn,
               const float* __restrict__ kn, int rope, float base, const int* __restrict__ posp, int T,
               __half* __restrict__ q, __half* __restrict__ k, __half* __restrict__ vh) {
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gw >= T * kPrepHeads) return;
    const int t = gw / kPrepHeads, hi = gw % kPrepHeads, d = 4 * lane;
    if (hi >= QH + KVH) {
        const int h = hi - QH - KVH;
        const float4 a = *reinterpret_cast<const float4*>(v + (int64_t)t * KVD + h * HD + d);
        __half2* o = reinterpret_cast<__half2*>(vh + ((int64_t)t * KVH + h) * HD + d);
        o[0] = __floats2half2_rn(a.x, a.y);
        o[1] = __floats2half2_rn(a.z, a.w);
        return;
    }
    const bool isq = hi < QH;
    const int h = isq ? hi : hi - QH;
    const float* src = qkg + (int64_t)t * QKG + (isq ? h * HD : QD + h * HD);
    const float* w = isq ? qn : kn;
    float4 a = *reinterpret_cast<const float4*>(src + d);
    const float s = rsqrtf(warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w) / HD + EPS);
    a.x *= s * w[d], a.y *= s * w[d + 1], a.z *= s * w[d + 2], a.w *= s * w[d + 3];
    if (rope) {
        const double p = (double)(*posp + t);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i = d / 2 + u;  // pair (2i, 2i + 1)
            const double ang = fmod(p * pow((double)base, -2.0 * i / HD), 6.283185307179586);
            float sn, cs;
            sincosf((float)ang, &sn, &cs);
            float& x0 = u == 0 ? a.x : a.z;
            float& x1 = u == 0 ? a.y : a.w;
            const float r0 = x0 * cs - x1 * sn, r1 = x0 * sn + x1 * cs;
            x0 = r0, x1 = r1;
        }
    }
    __half2* o =
        reinterpret_cast<__half2*>(isq ? q + ((int64_t)t * QH + h) * HD + d : k + ((int64_t)t * KVH + h) * HD + d);
    o[0] = __floats2half2_rn(a.x, a.y);
    o[1] = __floats2half2_rn(a.z, a.w);
}

// 16-byte pieces: 2 x KVH x HD / 8 a position
__global__ void k_kv_store(const __half* __restrict__ k, const __half* __restrict__ v, __half* __restrict__ ck,
                           __half* __restrict__ cv, int ring, const int* __restrict__ posp, int first, int n) {
    constexpr int per = KVD / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * per) return;
    const int pos = *posp;
    const int t = first + i / per, piece = i % per;
    const int64_t slot = (int64_t)((pos + t) % ring);
    reinterpret_cast<uint4*>(ck + slot * KVD)[piece] = reinterpret_cast<const uint4*>(k + (int64_t)t * KVD)[piece];
    reinterpret_cast<uint4*>(cv + slot * KVD)[piece] = reinterpret_cast<const uint4*>(v + (int64_t)t * KVD)[piece];
}

// every position of the window into the host copy
__global__ void k_kv_host(const __half* __restrict__ k, const __half* __restrict__ v, __half* hk, __half* hv,
                          const int* __restrict__ posp, int n) {
    constexpr int per = KVD / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * per) return;
    const int pos = *posp;
    const int t = i / per, piece = i % per;
    const int64_t at = (int64_t)(pos + t) * KVD;
    reinterpret_cast<uint4*>(hk + at)[piece] = reinterpret_cast<const uint4*>(k + (int64_t)t * KVD)[piece];
    reinterpret_cast<uint4*>(hv + at)[piece] = reinterpret_cast<const uint4*>(v + (int64_t)t * KVD)[piece];
}

// ---- attention: 64 rows (4 tokens x 16 heads of one KV head) a block, 4 warps of 16 rows, keys in tiles of 64 ----

constexpr int BM = 64, BN = 64, LDS = HD + 8, kAttnThreads = 128, kMaxPartRows = 512;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const __half* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const __half* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

struct AttnArgs {
    const __half *q, *k, *v;
    const __half *ck, *cv, *hk, *hv;
    const int* posp;
    int ring, T, window, splits;
    float scale;  // log2(e) / sqrt(HD)
    float *part, *out;
    // a piece of the keys (khi >= 0): only keys klo..khi, from the staged copy sk / sv of positions s0.. when given,
    // the result a partial (part, split 0) for attn_fold
    const __half *sk = nullptr, *sv = nullptr;
    int s0 = 0, klo = 0, khi = -1;
};

// a tile of BN keys from c0 into s (keys past hi zero): the window's own from pos on, the ring's, or (older than the
// ring keeps) the host copy's, read plainly (cp.async takes device memory)
__device__ __forceinline__ void load_tile(__half (*s)[LDS], const __half* own, const __half* cache, const __half* host,
                                          const __half* stage, int s0, int ring, int pos, int c0, int lo, int hi,
                                          int g) {
    const int oldest = host != nullptr ? pos - (ring - MAXQT) : 0;
#pragma unroll
    for (int j = 0; j < BN * HD / 8 / kAttnThreads; ++j) {
        const int i = threadIdx.x + j * kAttnThreads, r = i / (HD / 8), piece = i % (HD / 8);
        const int c = c0 + r;
        const bool ok = c <= hi && c >= lo;
        if (stage != nullptr) {
            cp16(&s[r][8 * piece], ok ? stage + ((int64_t)(c - s0) * KVH + g) * HD + 8 * piece : stage, ok);
            continue;
        }
        if (ok && c < oldest) {
            *reinterpret_cast<uint4*>(&s[r][8 * piece]) =
                *reinterpret_cast<const uint4*>(host + ((int64_t)c * KVH + g) * HD + 8 * piece);
            continue;
        }
        const __half* src = !ok        ? own
                            : c >= pos ? own + ((int64_t)(c - pos) * KVH + g) * HD + 8 * piece
                                       : cache + ((int64_t)(c % ring) * KVH + g) * HD + 8 * piece;
        cp16(&s[r][8 * piece], src, ok);
    }
}

__global__ void __launch_bounds__(kAttnThreads) k_attn(AttnArgs A) {
    __shared__ __align__(16) __half sK[BN][LDS];
    __shared__ __align__(16) __half sV[BN][LDS];
    const int g = blockIdx.y, z = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3, pos = *A.posp;
    const int nrows = A.T * GQ, R0 = blockIdx.x * BM;
    const int tlast = min(A.T - 1, (R0 + BM - 1) / GQ);
    const bool piece = A.khi >= 0;
    const int hi = piece ? min(pos + tlast, A.khi) : pos + tlast;
    const int lo = max(A.window ? max(0, pos + R0 / GQ - WIN + 1) : 0, A.klo);
    const int t0 = lo / BN, ntiles = hi < lo ? 0 : hi / BN - t0 + 1;
    const int per = (ntiles + A.splits - 1) / A.splits;
    const int ta = t0 + z * per, tb = min(t0 + ntiles, ta + per);

    // the block's 64 query rows into sK, then each warp's 16 into registers
#pragma unroll
    for (int j = 0; j < BM * HD / 8 / kAttnThreads; ++j) {
        const int i = threadIdx.x + j * kAttnThreads, r = i / (HD / 8), piece = i % (HD / 8);
        const int R = R0 + r;
        const bool ok = R < nrows;
        const int t = ok ? R / GQ : 0, h = g * GQ + (ok ? R % GQ : 0);
        cp16(&sK[r][8 * piece], A.q + ((int64_t)t * QH + h) * HD + 8 * piece, ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    uint32_t qf[HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk)
        ldsm_x4(qf[kk], &sK[warp * 16 + (((lane >> 3) & 1) << 3) + (lane & 7)][kk * 16 + ((lane >> 4) << 3)]);
    __syncthreads();

    // the two rows this thread holds: their positions and first visible keys
    int rp[2], rlo[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int R = R0 + warp * 16 + gid + 8 * u;
        if (R < nrows) {
            rp[u] = pos + R / GQ;
            rlo[u] = max(A.window ? rp[u] - WIN + 1 : 0, A.klo);
            if (piece) rp[u] = min(rp[u], A.khi);
        } else {
            rp[u] = -1, rlo[u] = 0;
        }
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[HD / 8][4] = {};

    for (int tile = ta; tile < tb; ++tile) {
        const int c0 = tile * BN;
        load_tile(sK, A.k, A.ck, A.hk, A.sk, A.s0, A.ring, pos, c0, lo, hi, g);
        cp_commit();
        load_tile(sV, A.v, A.cv, A.hv, A.sv, A.s0, A.ring, pos, c0, lo, hi, g);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float s[BN / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk)
#pragma unroll
            for (int jj = 0; jj < BN / 16; ++jj) {
                uint32_t b[4];
                ldsm_x4(b, &sK[jj * 16 + ((lane >> 4) << 3) + (lane & 7)][kk * 16 + (((lane >> 3) & 1) << 3)]);
                mma16816(s[2 * jj], qf[kk], b[0], b[1]);
                mma16816(s[2 * jj + 1], qf[kk], b[2], b[3]);
            }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < BN / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int u = e >> 1, c = c0 + 8 * j + 2 * tig + (e & 1);
                const bool ok = c <= rp[u] && c >= rlo[u];
                s[j][e] = ok ? s[j][e] * A.scale : -INFINITY;
                mx[u] = fmaxf(mx[u], s[j][e]);
            }
        float alpha[2], mu[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            mx[u] = fmaxf(mx[u], __shfl_xor_sync(0xffffffffu, mx[u], 1));
            mx[u] = fmaxf(mx[u], __shfl_xor_sync(0xffffffffu, mx[u], 2));
            const float mn = fmaxf(m[u], mx[u]);
            mu[u] = mn == -INFINITY ? 0.0f : mn;
            alpha[u] = exp2f(m[u] - mu[u]);
            m[u] = mn;
            l[u] *= alpha[u];
        }
#pragma unroll
        for (int j = 0; j < BN / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int u = e >> 1;
                s[j][e] = exp2f(s[j][e] - mu[u]);
                l[u] += s[j][e];
            }
#pragma unroll
        for (int dt = 0; dt < HD / 8; ++dt) {
            o[dt][0] *= alpha[0], o[dt][1] *= alpha[0];
            o[dt][2] *= alpha[1], o[dt][3] *= alpha[1];
        }
        cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BN / 16; ++ks) {
            const uint32_t a[4] = {pack_h2(s[2 * ks][0], s[2 * ks][1]), pack_h2(s[2 * ks][2], s[2 * ks][3]),
                                   pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]),
                                   pack_h2(s[2 * ks + 1][2], s[2 * ks + 1][3])};
#pragma unroll
            for (int dd = 0; dd < HD / 16; ++dd) {
                uint32_t b[4];
                ldsm_x4_t(b, &sV[ks * 16 + (((lane >> 3) & 1) << 3) + (lane & 7)][dd * 16 + ((lane >> 4) << 3)]);
                mma16816(o[2 * dd], a, b[0], b[1]);
                mma16816(o[2 * dd + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        l[u] += __shfl_xor_sync(0xffffffffu, l[u], 1);
        l[u] += __shfl_xor_sync(0xffffffffu, l[u], 2);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int R = R0 + warp * 16 + gid + 8 * u;
        if (R >= nrows) continue;
        const int t = R / GQ, h = g * GQ + R % GQ;
        const int64_t row = (int64_t)t * QH + h;
        if (A.splits == 1 && !piece) {
            float* y = A.out + row * HD;
            const float inv = 1.0f / l[u];
#pragma unroll
            for (int dt = 0; dt < HD / 8; ++dt)
                *reinterpret_cast<float2*>(y + 8 * dt + 2 * tig) =
                    make_float2(o[dt][2 * u] * inv, o[dt][2 * u + 1] * inv);
        } else {
            float* p = A.part + ((int64_t)z * A.T * QH + row) * (HD + 2);
            if (tig == 0) p[0] = m[u], p[1] = l[u];
#pragma unroll
            for (int dt = 0; dt < HD / 8; ++dt)
                *reinterpret_cast<float2*>(p + 2 + 8 * dt + 2 * tig) = make_float2(o[dt][2 * u], o[dt][2 * u + 1]);
        }
    }
}

// one block of HD threads a (token, head) row: a piece's partials (m, l, o; `splits` of them, `rows` rows apart) folded
// into the row's running one (first: none yet); a partial with no keys for the row (m = -inf) changes nothing
__global__ void __launch_bounds__(HD)
    k_attn_fold(float* __restrict__ acc, const float* __restrict__ part, int splits, int64_t rows, int first) {
    const int64_t row = blockIdx.x;
    const int d = threadIdx.x;
    float* a = acc + row * (HD + 2);
    float M = first ? -INFINITY : a[0], L = first ? 0.0f : a[1], O = first ? 0.0f : a[2 + d];
    for (int z = 0; z < splits; ++z) {
        const float* p = part + ((int64_t)z * rows + row) * (HD + 2);
        const float pm = p[0];
        if (pm == -INFINITY) continue;
        const float m = fmaxf(M, pm), wa = M == -INFINITY ? 0.0f : exp2f(M - m), wp = exp2f(pm - m);
        L = L * wa + p[1] * wp, O = O * wa + p[2 + d] * wp, M = m;
    }
    __syncthreads();
    a[2 + d] = O;
    if (d == 0) a[0] = M, a[1] = L;
}

__global__ void __launch_bounds__(HD) k_attn_finish(const float* __restrict__ acc, float* __restrict__ out) {
    const int64_t row = blockIdx.x;
    out[row * HD + threadIdx.x] = acc[row * (HD + 2) + 2 + threadIdx.x] / acc[row * (HD + 2) + 1];
}

// one block of HD threads a (token, head) row: the splits' partials into its output
__global__ void __launch_bounds__(HD)
    k_attn_join(const float* __restrict__ part, int splits, int rows, float* __restrict__ out) {
    const int64_t row = blockIdx.x;
    const int d = threadIdx.x;
    float M = -INFINITY;
    for (int z = 0; z < splits; ++z) M = fmaxf(M, part[((int64_t)z * rows + row) * (HD + 2)]);
    float L = 0.0f, acc = 0.0f;
    for (int z = 0; z < splits; ++z) {
        const float* p = part + ((int64_t)z * rows + row) * (HD + 2);
        if (p[0] == -INFINITY) continue;
        const float w = exp2f(p[0] - M);
        L += p[1] * w;
        acc += p[2 + d] * w;
    }
    out[row * HD + d] = acc / L;
}

__global__ void k_gate_mul(float* __restrict__ o, const float* __restrict__ qkg, int T) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * QD) return;
    const int64_t t = i / QD, j = i % QD;
    const float g = qkg[t * QKG + QD + KVD + j];
    o[i] *= 1.0f / (1.0f + expf(-g));
}

__global__ void k_prep_h_swiglu(const float* __restrict__ gu, int T, int nwin, uint2* __restrict__ frag) {
    constexpr int ns = FF / 16;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)nwin * 2 * ns * 32) return;
    const int lane = (int)(i % 32), s = (int)((i / 32) % ns), pl = (int)((i / 32 / ns) % 2), win = (int)(i / 64 / ns);
    const int t = win * 16 + pl * 8 + (lane >> 2), k = 16 * s + 4 * (lane & 3);
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    if (t < T) {
        const float4 gv = *reinterpret_cast<const float4*>(gu + (int64_t)t * 2 * FF + k);
        const float4 uv = *reinterpret_cast<const float4*>(gu + (int64_t)t * 2 * FF + FF + k);
        const float gg[4] = {gv.x, gv.y, gv.z, gv.w}, uu[4] = {uv.x, uv.y, uv.z, uv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = gg[j] / (1.0f + expf(-gg[j])) * uu[j];
    }
    frag[i] = make_uint2(pack_h2(r[0], r[1]), pack_h2(r[2], r[3]));
}

__global__ void k_softcap(float* __restrict__ y, int64_t n, float scale, float cap) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(y[i] * scale / cap);
}

__global__ void __launch_bounds__(1024) k_argmax(const float* __restrict__ x, int n, int32_t* __restrict__ out) {
    const float* r = x + (int64_t)blockIdx.x * n;
    float best = -INFINITY;
    int bi = n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (r[i] > best) best = r[i], bi = i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    __shared__ float sb[32];
    __shared__ int si[32];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sb[w] = best, si[w] = bi;
    __syncthreads();
    if (w != 0) return;
    best = l < (int)(blockDim.x >> 5) ? sb[l] : -INFINITY;
    bi = l < (int)(blockDim.x >> 5) ? si[l] : n;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (l == 0) out[blockIdx.x] = bi;
}

// ---- the 32 largest of a row: 128 parts of a row to 32 each, then the 4,096 candidates to 32 ----

constexpr int kTop = 32, kParts = 128, kPart = (V + kParts - 1) / kParts;

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

template <int P>
__device__ __forceinline__ void insert(float (&v)[P], int (&ix)[P], float x, int xi) {
#pragma unroll
    for (int j = 0; j < P; ++j)
        if (better(x, xi, v[j], ix[j])) {
            const float tv = v[j];
            const int ti = ix[j];
            v[j] = x, ix[j] = xi;
            x = tv, xi = ti;
        }
}

// the warp's 32 best of its lanes' sorted lists (each lane's best first) to ov / oi: 32 times the best head, which its
// lane drops
template <int P>
__device__ __forceinline__ void warp_top32(float (&v)[P], int (&ix)[P], int lane, float* ov, int* oi) {
    for (int k = 0; k < kTop; ++k) {
        float bv = v[0];
        int bi = ix[0], bl = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float xv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int xi = __shfl_xor_sync(0xffffffffu, bi, o), xl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (better(xv, xi, bv, bi)) bv = xv, bi = xi, bl = xl;
        }
        if (lane == 0) ov[k] = bv, oi[k] = bi;
        if (lane == bl) {
#pragma unroll
            for (int j = 0; j + 1 < P; ++j) v[j] = v[j + 1], ix[j] = ix[j + 1];
            v[P - 1] = -INFINITY, ix[P - 1] = 0x7fffffff;
        }
    }
}

// a block's 32 best of n values (v[i] with index idx[i], or base + i when idx is null) to ov / oi; W warps, each
// thread holding at most P of them
template <int W, int P>
__device__ void block_top32(const float* v, const int32_t* idx, int base, int n, float* ov, int32_t* oi) {
    __shared__ float cv[W * kTop];
    __shared__ int ci[W * kTop];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float lv[P];
    int li[P];
#pragma unroll
    for (int j = 0; j < P; ++j) lv[j] = -INFINITY, li[j] = 0x7fffffff;
#pragma unroll
    for (int u = 0; u < P; ++u) {
        const int i = t + 32 * W * u;
        if (i < n) insert(lv, li, v[i], idx != nullptr ? idx[i] : base + i);
    }
    warp_top32(lv, li, lane, cv + w * kTop, ci + w * kTop);
    __syncthreads();
    if (w != 0) return;
    float bv[W];
    int bi[W];
#pragma unroll
    for (int j = 0; j < W; ++j) bv[j] = -INFINITY, bi[j] = 0x7fffffff;
#pragma unroll
    for (int u = 0; u < W; ++u) insert(bv, bi, cv[lane + kTop * u], ci[lane + kTop * u]);
    warp_top32(bv, bi, lane, ov, oi);
}

__global__ void __launch_bounds__(256) k_top_parts(const float* __restrict__ x, float* sv, int32_t* si) {
    const int r = blockIdx.x, p = blockIdx.y, a = p * kPart, n = min(kPart, V - a);
    block_top32<8, (kPart + 255) / 256>(x + (int64_t)r * V + a, nullptr, a, n, sv + ((int64_t)r * kParts + p) * kTop,
                                        si + ((int64_t)r * kParts + p) * kTop);
}

__global__ void __launch_bounds__(512) k_top_join(const float* sv, const int32_t* si, float* vals, int32_t* ids) {
    const int r = blockIdx.x;
    block_top32<16, kParts * kTop / 512>(sv + (int64_t)r * kParts * kTop, si + (int64_t)r * kParts * kTop, 0,
                                         kParts * kTop, vals + (int64_t)r * kTop, ids + (int64_t)r * kTop);
}

unsigned blocks(int64_t n, int per) {
    return (unsigned)((n + per - 1) / per);
}

}  // namespace

void embed_q8(const uint8_t* raw, int64_t row_bytes, int T, float* x, cudaStream_t st) {
    k_embed_q8<<<T, kNormThreads, 0, st>>>(raw, row_bytes, x);
    check("embed");
}

void rms_norm(const float* x, const float* w, float* y, int T, int n, float eps, cudaStream_t st) {
    if (n % 4 != 0) throw std::runtime_error("mg rms_norm: n a multiple of 4");
    k_rms<<<T, kNormThreads, 0, st>>>(x, w, y, n, eps);
    check("rms");
}

void post_add(float* x, const float* y, const float* w, int T, int n, float eps, cudaStream_t st) {
    if (n % 4 != 0) throw std::runtime_error("mg post_add: n a multiple of 4");
    k_post_add<<<T, kNormThreads, 0, st>>>(x, y, w, n, eps);
    check("post_add");
}

void qkv_prep(const float* qkg, const float* v, const float* qn, const float* kn, bool rope, float base, const int* pos,
              int T, __half* q, __half* k, __half* vh, cudaStream_t st) {
    k_qkv_prep<<<blocks((int64_t)T * kPrepHeads, 4), 128, 0, st>>>(qkg, v, qn, kn, rope ? 1 : 0, base, pos, T, q, k,
                                                                   vh);
    check("qkv_prep");
}

void kv_store(const __half* k, const __half* v, const KvLayer& c, const int* pos, int T, cudaStream_t st) {
    const int first = T > c.ring ? T - c.ring : 0, n = T - first;
    k_kv_store<<<blocks((int64_t)n * (KVD / 8), 256), 256, 0, st>>>(k, v, c.k, c.v, c.ring, pos, first, n);
    if (c.hk != nullptr) k_kv_host<<<blocks((int64_t)T * (KVD / 8), 256), 256, 0, st>>>(k, v, c.hk, c.hv, pos, T);
    check("kv_store");
}

uint64_t attn_part_floats(int) {
    return (uint64_t)kMaxPartRows * QH * (HD + 2);
}

int attn_splits(int pos, int T, bool window) {
    const int nrb = (T * GQ + BM - 1) / BM;
    const int span = window ? WIN + T : pos + T, ntiles = (span + BN - 1) / BN + 1;
    const int splits = std::max(1, 2 * 96 / (nrb * KVH));
    return std::min({splits, std::max(1, ntiles / 4), std::max(1, kMaxPartRows / T)});
}

void attention(const __half* q, const __half* k, const __half* v, const KvLayer& c, const int* pos, int T, bool window,
               int splits, float* part, float* out, cudaStream_t st) {
    if (T < 1 || splits < 1 || (splits > 1 && splits * T > kMaxPartRows) || (window && c.ring < WIN + MAXQT) ||
        (c.hk != nullptr && c.ring < 2 * MAXQT))
        throw std::runtime_error("mg attention: bad window, splits or cache");
    const int nrb = (T * GQ + BM - 1) / BM;
    AttnArgs A{q,    k,  v, c.k, c.v, c.hk, c.hv, pos, c.ring, T, window ? 1 : 0, splits, kLog2e / sqrtf((float)HD),
               part, out};
    k_attn<<<dim3(nrb, KVH, splits), kAttnThreads, 0, st>>>(A);
    check("attention");
    if (splits > 1) {
        k_attn_join<<<T * QH, HD, 0, st>>>(part, splits, T * QH, out);
        check("attention join");
    }
}

void attention_staged(const __half* q, const __half* k, const __half* v, const KvLayer& c, const Staging& sg,
                      const int* posd, int pos, int T, float* out, cudaStream_t st) {
    const int oldest = pos - (c.ring - MAXQT);
    if (c.hk == nullptr || oldest <= 0 || T * QH > sg.rows)
        throw std::runtime_error("mg attention_staged: a pass over keys older than the ring, at most rows");
    const int nrb = (T * GQ + BM - 1) / BM;
    // a piece's keys split among enough blocks to fill the card (a decoding window has only a few row blocks)
    auto pass = [&](const __half* sk, const __half* sv, int klo, int khi, bool first) {
        const int ntiles = (std::min(khi, pos + T - 1) - klo) / BN + 2;
        const int splits = std::max(1, std::min({192 / (nrb * KVH), sg.rows / (T * QH), ntiles / 4}));
        AttnArgs A{q,       k,  v, c.k, c.v, nullptr, nullptr, posd, c.ring, T, 0, splits, kLog2e / sqrtf((float)HD),
                   sg.part, out};
        A.sk = sk, A.sv = sv, A.s0 = klo, A.klo = klo, A.khi = khi;
        k_attn<<<dim3(nrb, KVH, splits), kAttnThreads, 0, st>>>(A);
        check("attention piece");
        k_attn_fold<<<T * QH, HD, 0, st>>>(sg.acc, sg.part, splits, (int64_t)T * QH, first ? 1 : 0);
        check("attention fold");
    };
    if (cudaEventRecord(sg.ready, st) != cudaSuccess || cudaStreamWaitEvent(sg.copy, sg.ready, 0) != cudaSuccess)
        throw std::runtime_error("mg attention_staged: event");
    int b = 0;
    for (int p = 0; p < oldest; p += sg.positions, b ^= 1) {
        const int n = std::min(sg.positions, oldest - p);
        const uint64_t bytes = (uint64_t)n * KVD * 2;
        if (cudaStreamWaitEvent(sg.copy, sg.done[b], 0) != cudaSuccess ||
            cudaMemcpyAsync(sg.k[b], c.host_k + (int64_t)p * KVD, bytes, cudaMemcpyHostToDevice, sg.copy) !=
                cudaSuccess ||
            cudaMemcpyAsync(sg.v[b], c.host_v + (int64_t)p * KVD, bytes, cudaMemcpyHostToDevice, sg.copy) !=
                cudaSuccess ||
            cudaEventRecord(sg.copied[b], sg.copy) != cudaSuccess ||
            cudaStreamWaitEvent(st, sg.copied[b], 0) != cudaSuccess)
            throw std::runtime_error("mg attention_staged: staging the older keys");
        pass(sg.k[b], sg.v[b], p, p + n - 1, p == 0);
        if (cudaEventRecord(sg.done[b], st) != cudaSuccess) throw std::runtime_error("mg attention_staged: event");
    }
    pass(nullptr, nullptr, oldest, INT_MAX, false);  // the newest keys: the ring's and the window's own
    k_attn_finish<<<T * QH, HD, 0, st>>>(sg.acc, out);
    check("attention finish");
}

void gate_mul(float* o, const float* qkg, int T, cudaStream_t st) {
    k_gate_mul<<<blocks((int64_t)T * QD, 256), 256, 0, st>>>(o, qkg, T);
    check("gate");
}

void prep_h_swiglu(const float* gu, int T, uint2* frag, cudaStream_t st) {
    const int nwin = (T + 15) / 16;
    const int64_t n = (int64_t)nwin * 2 * (FF / 16) * 32;
    k_prep_h_swiglu<<<blocks(n, 256), 256, 0, st>>>(gu, T, nwin, frag);
    check("prep_h_swiglu");
}

void softcap(float* y, int64_t n, float scale, float cap, cudaStream_t st) {
    k_softcap<<<blocks(n, 256), 256, 0, st>>>(y, n, scale, cap);
    check("softcap");
}

void argmax_rows(const float* x, int n, int rows, int32_t* out, cudaStream_t st) {
    k_argmax<<<rows, 1024, 0, st>>>(x, n, out);
    check("argmax");
}

uint64_t topk_scratch(int rows) {
    return (uint64_t)rows * kParts * kTop;
}

void topk32(const float* x, int rows, float* sv, int32_t* si, float* vals, int32_t* ids, cudaStream_t st) {
    k_top_parts<<<dim3(rows, kParts), 256, 0, st>>>(x, sv, si);
    k_top_join<<<rows, 512, 0, st>>>(sv, si, vals, ids);
    check("topk32");
}

}  // namespace mg
