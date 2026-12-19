// Q6_K weights x a window of up to 16 tokens on int8 tensor cores (m16n8k16, one MMA per 16-value scale group).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

uint64_t tiled_q6k_bytes(int64_t n_out, int K);
/// Reorders a Q6_K matrix into the tile layout mmv_q6k reads (same bytes).
void tile_q6k(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for a tiled Q6_K W; n_out a multiple of 16.
void mmv_q6k(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
/// mmv_q6k for two windows of activations, a (16 tokens) to ya and b (up to 16 more) to yb: the same outputs as two
/// calls, the weights read from memory once
void mmv_q6k_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                  cudaStream_t st);

/// mmv_q6k over nwin 16-token windows on the fp16 tensor cores (activations from prep_h, see mmg.cuh): equal up to
/// rounding, the weights read once a block of 8 windows.
void mmh_q6k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, int nwin, float* y, cudaStream_t st);

/// The int8 chunk matmul (activations from prep_q8, see mmq.cuh).
void mmq_q6k(const uint8_t* W, int64_t n_out, int K, const uint2* frag, const float2* sc, int nwin, float* y,
             cudaStream_t st);

}  // namespace q4
