// The fp16 chunk matmul for IQ4_XS and IQ4_NL weights (mmh.cuh) and the windows' fp16 activations.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "int8mm.cuh"
#include "mmg.cuh"
#include "mmh.cuh"
#include "mmq.cuh"

namespace q4 {
namespace {

// x [T][K] to the fp16 fragments of ceil(T / 16) windows (mmh.cuh, zeros past T): a thread per (window, plane,
// 16-step, lane)
__global__ void k_prep_h(const float* __restrict__ x, int T, int nwin, int K, uint2* __restrict__ frag) {
    const int ns = K / 16;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)nwin * 2 * ns * 32) return;
    const int lane = (int)(i % 32), s = (int)((i / 32) % ns), pl = (int)((i / 32 / ns) % 2), win = (int)(i / 64 / ns);
    const int t = win * 16 + pl * 8 + (lane >> 2), k = 16 * s + 4 * (lane & 3);
    const float4 v = t < T ? *reinterpret_cast<const float4*>(x + (int64_t)t * K + k) : make_float4(0.f, 0.f, 0.f, 0.f);
    frag[i] = make_uint2(hgemm::h2(v.x, v.y), hgemm::h2(v.z, v.w));
}

// a warp per (token, 32-block): the int8 codes (round to nearest of value / d, d = amax / 127) into the lanes' bytes
// of its window's fragment, d and d * sum of the codes into the scales
template <bool SWIGLU>
__global__ void __launch_bounds__(256) k_prep_q8(const float* __restrict__ x, int T, int K, int ntok,
                                                 uint8_t* __restrict__ frag, float2* __restrict__ sc) {
    const int nkb = K / 32, w = blockIdx.x * 8 + (threadIdx.x >> 5), k = threadIdx.x & 31;
    if (w >= ntok * nkb) return;
    const int t = w / nkb, kb = w % nkb;
    float v = 0.0f;
    if (t < T) {
        if (SWIGLU) {
            const float g = x[(int64_t)t * 2 * K + kb * 32 + k], u = x[(int64_t)t * 2 * K + K + kb * 32 + k];
            v = g / (1.0f + expf(-g)) * u;
        } else {
            v = x[(int64_t)t * K + kb * 32 + k];
        }
    }
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const int q = amax > 0.0f ? (int)rintf(v / d) : 0;
    int sq = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const int win = t >> 4, plane = (t >> 3) & 1, lane = 4 * (t & 7) + ((k & 15) >> 2);
    frag[((((int64_t)win * nkb + kb) * 2 + plane) * 32 + lane) * 8 + 4 * (k >> 4) + (k & 3)] = (uint8_t)(int8_t)q;
    if (k == 0) sc[((int64_t)win * nkb + kb) * 16 + (t & 15)] = make_float2(d, d * (float)sq);
}

}  // namespace

void prep_q8(const float* x, int T, int K, bool swiglu, uint2* frag, float2* sc, cudaStream_t st) {
    if (K % 32 != 0) throw std::runtime_error("prep_q8: K a multiple of 32");
    const int ntok = (T + 15) / 16 * 16;
    const int64_t n = (int64_t)ntok * (K / 32);
    uint8_t* f = reinterpret_cast<uint8_t*>(frag);
    if (swiglu)
        k_prep_q8<true><<<(unsigned)((n + 7) / 8), 256, 0, st>>>(x, T, K, ntok, f, sc);
    else
        k_prep_q8<false><<<(unsigned)((n + 7) / 8), 256, 0, st>>>(x, T, K, ntok, f, sc);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("prep_q8: ") + cudaGetErrorString(e));
}

namespace hgemm {
namespace {

__global__ void __launch_bounds__(256)
    k_act_sums(const uint2* __restrict__ frag, int nwin, int K, float* __restrict__ sums) {
    const int ns = K / 16, nkb = K / 32, wi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (wi >= nwin * nkb) return;
    const int win = wi / nkb, kb = wi % nkb;
    float sx[4] = {};
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        const uint2 p0 = frag[((int64_t)win * 2 * ns + 2 * kb + st) * 32 + lane];
        const uint2 p1 = frag[((int64_t)(win * 2 + 1) * ns + 2 * kb + st) * 32 + lane];
        const uint32_t a[4] = {p0.x, p1.x, p0.y, p1.y};
        mma_f16(sx, a, kOnesH2, kOnesH2);
    }
    if ((lane & 3) == 0) {
        sums[(int64_t)wi * 16 + (lane >> 2)] = sx[0];
        sums[(int64_t)wi * 16 + (lane >> 2) + 8] = sx[2];
    }
}

}  // namespace

void act_sums_h(const uint2* frag, int nwin, int K, float* sums, cudaStream_t st) {
    k_act_sums<<<(unsigned)((nwin * (K / 32) + 7) / 8), 256, 0, st>>>(frag, nwin, K, sums);
}

}  // namespace hgemm

void prep_h(const float* x, int T, int K, uint2* frag, cudaStream_t st) {
    if (K % 16 != 0) throw std::runtime_error("prep_h: K a multiple of 16");
    const int nwin = (T + 15) / 16;
    const int64_t n = (int64_t)nwin * 2 * (K / 16) * 32;
    k_prep_h<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, T, nwin, K, frag);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("prep_h: ") + cudaGetErrorString(e));
}

void mmh_iq4xs(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st) {
    hgemm::launch<hgemm::HIq4, 8>(W, rows, K, frag, nwin, y, st, "mmh iq4xs");
}

void mmh_iq4nl(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st) {
    hgemm::launch<hgemm::HIq4Nl, 8>(W, rows, K, frag, nwin, y, st, "mmh iq4nl");
}

}  // namespace q4
