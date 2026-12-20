#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "geo.hpp"

namespace m5 {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/// sum of v over the block (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ inline float block_sum(float v) {
    __shared__ float part[32];
    __syncthreads();
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) part[w] = v;
    __syncthreads();
    v = l < nw ? part[l] : 0.f;
    return warp_sum(v);
}

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + __expf(-x));
}
__device__ __forceinline__ float bf(uint16_t h) {
    return __uint_as_float(uint32_t(h) << 16);
}
__device__ __forceinline__ float pow2(int e) {
    return __uint_as_float(uint32_t(e + 127) << 23);
}
__device__ __forceinline__ float e8m0(uint8_t e) {
    return __uint_as_float(e ? uint32_t(e) << 23 : 0x00400000u);
}
__device__ __forceinline__ float sqrelu1(float v) {
    v = geo::CLAMP * tanhf(v / geo::CLAMP);
    return v > 0.f ? v * v : 0.f;
}

__device__ __forceinline__ float2 fp8x2(uint16_t c) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(c, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

__device__ __forceinline__ float fp8(uint8_t c) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

/// the upward power-of-two scale that maps amax onto E4M3's 448
__device__ __forceinline__ float ue8m0(float amax) {
    float s = amax / 448.f;
    return __uint_as_float((__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

inline int blocks(int64_t n, int b) {
    return int((n + b - 1) / b);
}

}  // namespace
}  // namespace m5
