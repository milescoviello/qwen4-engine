// Matmuls over a prompt chunk on the fp16 tensor cores: weights x many 16-token windows at once, the windows'
// activations fp16 (prep_h), back to back. Equal to the window kernels up to rounding.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace q4 {

/// x [T][K] as the fp16 activations of ceil(T / 16) windows for the mmh matmuls (zeros past T).
void prep_h(const float* x, int T, int K, uint2* frag, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for the nwin * 16 tokens of the windows (tiled IQ4_XS, rows a multiple of 16).
void mmh_iq4xs(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st);
/// The same for tiled IQ4_NL.
void mmh_iq4nl(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st);
/// the same for tiled Q8_0 (mmv.cuh: tile_q8)
void mmh_q8(const uint8_t* W, int64_t rows, int K, const uint2* frag, int nwin, float* y, cudaStream_t st);

}  // namespace q4
