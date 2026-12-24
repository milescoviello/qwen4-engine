#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

uint64_t tiled_q5k_bytes(int64_t n_out, int K);
void tile_q5k(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
void mmv_q5k(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);

void mmh_q5k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, int nwin, float* sums, float* y,
             cudaStream_t st);

void mmq_q5k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, const float2* sc, int nwin, float* y,
             cudaStream_t st);

}  // namespace q4
