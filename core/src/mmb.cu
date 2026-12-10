#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mmb.cuh"

namespace q4 {
namespace {

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mmb ") + w + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t bf16_bits(float v) {
    return __float_as_uint(v) + 0x7FFFu + ((__float_as_uint(v) >> 16) & 1u);
}

// round to bf16 (nearest even), return the bf16 bits and the residual
__device__ __forceinline__ uint32_t split_bf16(float v, float& rest) {
    const uint32_t b = bf16_bits(v) >> 16;
    rest = v - __uint_as_float(b << 16);
    return b;
}

// one thread per (token, k16 step, lane c): the 4 values k = 16 s + 4c .. +3
__global__ void k_prep(const float* __restrict__ x, int T, int K, int nt, uint4* frag) {
    const int ns = K / 16;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nt * ns * 4) return;
    const int c = i & 3, s = (i >> 2) % ns, t = (i >> 2) / ns;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (t < T) {
        const float* p = x + (int64_t)t * K + 16 * s + 4 * c;
        const float4 f = make_float4(p[0], p[1], p[2], p[3]);
        v[0] = f.x;
        v[1] = f.y;
        v[2] = f.z;
        v[3] = f.w;
    }
    float r[4];
    uint32_t h[4], l[4];
    for (int j = 0; j < 4; ++j) {
        h[j] = split_bf16(v[j], r[j]);
        l[j] = bf16_bits(r[j]) >> 16;
    }
    frag[((uint64_t)(t >> 3) * ns + s) * 32 + 4 * (t & 7) + c] =
        make_uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), l[0] | (l[1] << 16), l[2] | (l[3] << 16));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// a warp: NT row tiles x the k16 steps [s0, s1); lane (n, c) reads 8 bytes of row n per step (k = 16 s + 4c .. +3)
template <int NT>
__global__ void __launch_bounds__(128)
    k_mmb(const uint16_t* __restrict__ W, int64_t rows, int K, const uint4* __restrict__ frag, int T, int split,
          float* __restrict__ out) {
    const int lane = threadIdx.x & 31, n = lane >> 2, c = lane & 3;
    const int64_t w = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t groups = (rows + 8 * NT - 1) / (8 * NT);
    if (w >= groups * split) return;
    const int64_t g = w % groups;
    const int chunk = (int)(w / groups);
    const int ns = K / 16, s0 = (int)((int64_t)ns * chunk / split), s1 = (int)((int64_t)ns * (chunk + 1) / split);
    const uint2* rp[NT];
    bool ok[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int64_t row = (g * NT + j) * 8 + n;
        ok[j] = row < rows;
        rp[j] = reinterpret_cast<const uint2*>(W + (ok[j] ? row : 0) * K + 4 * c);
    }
    const uint4* f0 = frag + lane;
    const uint4* f1 = frag + (uint64_t)ns * 32 + lane;
    float acc[NT][4] = {};
    uint2 cur[NT], nxt[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) cur[j] = s0 < s1 && ok[j] ? __ldg(rp[j] + 4 * s0) : make_uint2(0, 0);
    for (int s = s0; s < s1; ++s) {
        if (s + 1 < s1) {
#pragma unroll
            for (int j = 0; j < NT; ++j) nxt[j] = ok[j] ? __ldg(rp[j] + 4 * (s + 1)) : make_uint2(0, 0);
        }
        const uint4 a0 = __ldg(f0 + s * 32);
        const uint4 a1 = __ldg(f1 + s * 32);
        const uint32_t ah[4] = {a0.x, a1.x, a0.y, a1.y}, al[4] = {a0.z, a1.z, a0.w, a1.w};
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            mma_bf16(acc[j], ah, cur[j].x, cur[j].y);
            mma_bf16(acc[j], al, cur[j].x, cur[j].y);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) cur[j] = nxt[j];
    }
    float* o = out + (int64_t)chunk * 16 * rows;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = u < 2 ? n : n + 8;
            const int64_t row = (g * NT + j) * 8 + 2 * c + (u & 1);
            if (t < T && row < rows) o[(int64_t)t * rows + row] = acc[j][u];
        }
}

// y[t][o] = sum of the split partials in chunk order
__global__ void k_reduce(const float* __restrict__ part, int64_t rows, int T, int split, float* __restrict__ y) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * rows) return;
    const int t = (int)(i / rows);
    const int64_t o = i % rows;
    float a = 0.0f;
    for (int c = 0; c < split; ++c) a += part[((int64_t)c * 16 + t) * rows + o];
    y[i] = a;
}

// k_mmb over a prompt chunk: warp (group, chunk of k16 steps, block of G windows) in the window kernel's order of
// sums; partials to out[chunk][token][row] (or y itself when there is one chunk)
template <int NT, int G>
__global__ void __launch_bounds__(128)
    k_mmbg(const uint16_t* __restrict__ W, int64_t rows, int K, const uint4* __restrict__ frag, int nwin, int split,
           float* __restrict__ out) {
    const int lane = threadIdx.x & 31, n = lane >> 2, c = lane & 3;
    const int64_t w = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t groups = (rows + 8 * NT - 1) / (8 * NT);
    if (w >= groups * split) return;
    const int64_t g = w % groups;
    const int chunk = (int)(w / groups), w0 = blockIdx.y * G, nw = min(G, nwin - w0);
    const int ns = K / 16, s0 = (int)((int64_t)ns * chunk / split), s1 = (int)((int64_t)ns * (chunk + 1) / split);
    const int64_t T = (int64_t)nwin * 16;
    const uint2* rp[NT];
    bool ok[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int64_t row = (g * NT + j) * 8 + n;
        ok[j] = row < rows;
        rp[j] = reinterpret_cast<const uint2*>(W + (ok[j] ? row : 0) * K + 4 * c);
    }
    float acc[G][NT][4] = {};
    uint2 cur[NT], nxt[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) cur[j] = s0 < s1 && ok[j] ? __ldg(rp[j] + 4 * s0) : make_uint2(0, 0);
    for (int s = s0; s < s1; ++s) {
        if (s + 1 < s1) {
#pragma unroll
            for (int j = 0; j < NT; ++j) nxt[j] = ok[j] ? __ldg(rp[j] + 4 * (s + 1)) : make_uint2(0, 0);
        }
#pragma unroll
        for (int wi = 0; wi < G; ++wi) {
            if (wi >= nw) break;
            const uint4* f = frag + (uint64_t)(w0 + wi) * 2 * ns * 32 + lane;
            const uint4 a0 = __ldg(f + s * 32);
            const uint4 a1 = __ldg(f + (uint64_t)ns * 32 + s * 32);
            const uint32_t ah[4] = {a0.x, a1.x, a0.y, a1.y}, al[4] = {a0.z, a1.z, a0.w, a1.w};
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                mma_bf16(acc[wi][j], ah, cur[j].x, cur[j].y);
                mma_bf16(acc[wi][j], al, cur[j].x, cur[j].y);
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) cur[j] = nxt[j];
    }
    float* o = out + (int64_t)chunk * T * rows;
    for (int wi = 0; wi < nw; ++wi)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int64_t t = (int64_t)(w0 + wi) * 16 + (u < 2 ? n : n + 8);
                const int64_t row = (g * NT + j) * 8 + 2 * c + (u & 1);
                if (row < rows) o[t * rows + row] = acc[wi][j][u];
            }
}

// y[t][o] = the sum of the split partials of T tokens in chunk order
__global__ void k_reduce_t(const float* __restrict__ part, int64_t rows, int64_t T, int split, float* __restrict__ y) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rows) return;
    float a = 0.0f;
    for (int c = 0; c < split; ++c) a += part[(int64_t)c * T * rows + i];
    y[i] = a;
}

constexpr int NT = 2;

int split_for(int64_t rows, int K) {
    // enough warps to cover the GPU a few times over, each with at least 8 k16 steps
    const int64_t groups = (rows + 8 * NT - 1) / (8 * NT);
    int split = 1;
    while (groups * split < 4096 && K / 16 / (split * 2) >= 8) split *= 2;
    return split;
}

}  // namespace

uint64_t bact_bytes(int K) {
    return 2ull * (K / 16) * 32 * 16;
}

void prep_bf16(const float* x, int T, int K, BAct& a, cudaStream_t st) {
    if (K % 16 != 0 || T < 1 || T > 16) throw std::runtime_error("prep_bf16: K a multiple of 16, 1 to 16 tokens");
    constexpr int nt = 16;
    const int n = nt * (K / 16) * 4;
    k_prep<<<(n + 255) / 256, 256, 0, st>>>(x, T, K, nt, a.frag);
    a.T = T;
    a.K = K;
    check("prep");
}

uint64_t mmb_scratch_floats(int64_t rows, int K) {
    return (uint64_t)split_for(rows, K) * 16 * rows;
}

void prep_bf16_chunk(const float* x, int nwin, int K, uint4* frag, cudaStream_t st) {
    if (K % 16 != 0 || nwin < 1) throw std::runtime_error("prep_bf16_chunk: K a multiple of 16");
    const int n = nwin * 16 * (K / 16) * 4;
    k_prep<<<(n + 255) / 256, 256, 0, st>>>(x, nwin * 16, K, nwin * 16, frag);
    check("prep chunk");
}

uint64_t mmbg_scratch_floats(int64_t rows, int K, int nwin) {
    return (uint64_t)split_for(rows, K) * nwin * 16 * rows;
}

void mmg_bf16(const uint16_t* W, int64_t rows, int K, const uint4* frag, int nwin, float* y, float* scratch,
              cudaStream_t st) {
    constexpr int G = 8;
    if (K % 16 != 0 || nwin < 1) throw std::runtime_error("mmg_bf16: bad shape");
    const int split = split_for(rows, K);
    const int64_t warps = (rows + 8 * NT - 1) / (8 * NT) * split;
    k_mmbg<NT, G><<<dim3((unsigned)((warps + 3) / 4), (unsigned)((nwin + G - 1) / G)), 128, 0, st>>>(
        W, rows, K, frag, nwin, split, split > 1 ? scratch : y);
    check("mmbg");
    if (split > 1) {
        const int64_t n = (int64_t)nwin * 16 * rows;
        k_reduce_t<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(scratch, rows, (int64_t)nwin * 16, split, y);
        check("reduce chunk");
    }
}

void mmv_bf16(const uint16_t* W, int64_t rows, int K, const BAct& a, float* y, float* scratch, cudaStream_t st) {
    if (K % 16 != 0 || a.K != K || a.T < 1 || a.T > 16) throw std::runtime_error("mmv_bf16: bad shape");
    const int split = split_for(rows, K);
    const int64_t warps = (rows + 8 * NT - 1) / (8 * NT) * split;
    k_mmb<NT><<<(unsigned)((warps + 3) / 4), 128, 0, st>>>(W, rows, K, a.frag, a.T, split, split > 1 ? scratch : y);
    check("mmb");
    if (split > 1) {
        k_reduce<<<(unsigned)((a.T * rows + 255) / 256), 256, 0, st>>>(scratch, rows, a.T, split, y);
        check("reduce");
    }
}

}  // namespace q4
