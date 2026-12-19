// Q5_K weights x a window of up to 16 tokens on int8 tensor cores; activations as in mmv.cuh.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

uint64_t tiled_q5k_bytes(int64_t n_out, int K);
/// Reorders a Q5_K matrix into the tile layout mmv_q5k reads (same bytes).
void tile_q5k(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for a tiled Q5_K W; n_out a multiple of 16.
void mmv_q5k(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);

/// mmv_q5k over nwin 16-token windows on the fp16 tensor cores (activations from prep_h, see mmg.cuh): equal up to
/// rounding, the weights read once a block of 8 windows; sums: scratch of nwin * K / 2 floats for the windows'
/// activation sums, made once for all the rows.
void mmh_q5k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, int nwin, float* sums, float* y,
             cudaStream_t st);

/// The int8 chunk matmul (activations from prep_q8, see mmq.cuh): nwin windows, the weights read about once a call.
void mmq_q5k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, const float2* sc, int nwin, float* y,
             cudaStream_t st);

}  // namespace q4
