// Matmuls over a prompt chunk on the int8 tensor cores, the windows' activations quantized as the window kernels do:
// each token's outputs are the window kernels' (mmv.cuh) up to the order of the 32-block sums.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

/// x [T][K] (T a multiple of 16) as the int8 activations of T / 16 windows back to back (quantize_act each).
void quantize_chunk(const float* x, int T, int K, QAct& a, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for the nwin * 16 tokens of a's windows (tiled IQ4_XS, rows a multiple of 16).
void mmq_iq4xs(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st);
/// The same for tiled IQ4_NL and Q8_0.
void mmq_iq4nl(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st);
void mmq_q8(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st);
/// mmq_iq4nl with the int8 terms alone (no residual): an experiment's coarser activations.
void mmq_iq4nl_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st);
void mmq_q8_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st);

}  // namespace q4
