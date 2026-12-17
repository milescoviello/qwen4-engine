// The fp16 chunk matmul for IQ4_XS and IQ4_NL weights (mmh.cuh) and the windows' fp16 activations.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "int8mm.cuh"
#include "mmg.cuh"
#include "mmh.cuh"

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

}  // namespace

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

void mmh_q8(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st) {
    hgemm::launch<hgemm::HQ8, 8>(W, rows, K, frag, nwin, y, st, "mmh q8");
}

}  // namespace q4
