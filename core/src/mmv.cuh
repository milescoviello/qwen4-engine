// Quantized weights x a window of up to 16 tokens on int8 tensor cores (mma.m16n8k32).
// Activations carry two int8 terms per 32 values (x ~ dx qx + dr qr), so results are near fp32.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace q4 {

/// A window's activations in A-fragment order: frag[plane][kb][lane] (plane 0 = tokens 0-7, 1 = 8-15),
/// scale[kb][row] = {dx, dr} of tokens row and row + 8.
struct QAct {
    uint4* frag = nullptr;
    float4* scale = nullptr;
    int T = 0, K = 0;
};

uint64_t qact_frag_bytes(int K);
uint64_t qact_scale_bytes(int K);
void quantize_act(const float* x, int T, int K, QAct& a, cudaStream_t st);

uint64_t tiled_iq4xs_bytes(int64_t n_out, int K);
/// Reorders an IQ4_XS matrix into the tile layout mmv_iq4xs reads (same bytes).
void tile_iq4xs(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for a tiled W; n_out a multiple of 16.
void mmv_iq4xs(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);

}  // namespace q4
