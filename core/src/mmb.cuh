// BF16 weights x a window of up to 16 tokens on bf16 tensor cores (mma.m16n8k16, fp32 accumulate).
// Activations are split into two bf16 terms (x ~ hi + lo, about 16 significant bits); products are exact.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace q4 {

/// frag[plane][k16][lane] = {hi(k 4c, 4c+1), hi(4c+2, 4c+3), lo(...), lo(...)} for the token of the lane's row
/// (plane 0: tokens 0-7, plane 1: 8-15).
struct BAct {
    uint4* frag = nullptr;
    int T = 0, K = 0;
};

uint64_t bact_bytes(int K);
void prep_bf16(const float* x, int T, int K, BAct& a, cudaStream_t st);
/// Partial sums scratch for split-K: n_split x 16 x rows floats.
uint64_t mmb_scratch_floats(int64_t rows, int K);
/// y[t][o] = W[o] . x[t] for a row-major BF16 matrix of rows x K (K a multiple of 16).
void mmv_bf16(const uint16_t* W, int64_t rows, int K, const BAct& a, float* y, float* scratch, cudaStream_t st);

/// A prompt chunk's nwin 16-token windows in the BF16 activation form, back to back (bact_bytes(K) each).
void prep_bf16_chunk(const float* x, int nwin, int K, uint4* frag, cudaStream_t st);
/// Partial sums scratch of mmg_bf16.
uint64_t mmbg_scratch_floats(int64_t rows, int K, int nwin);
/// mmv_bf16 over nwin windows: the same outputs, each weight read once a block of 8 windows.
void mmg_bf16(const uint16_t* W, int64_t rows, int K, const uint4* frag, int nwin, float* y, float* scratch,
              cudaStream_t st);

}  // namespace q4
