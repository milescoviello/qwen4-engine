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

/// Several matrices of one stacked tensor in one launch: slot s uses matrix ids[s] (s when null), slots at or past
/// *count do nothing, and each slot's activations and outputs sit at the given strides (0 = shared).
struct MmvBatch {
    const int* ids = nullptr;
    const int* count = nullptr;
    const int* first = nullptr;           // routed: the slots from *first only (null: from 0)
    int id_base = 0;                      // routed: slot s takes matrix ids[s] - id_base of W
    const uint8_t* const* tab = nullptr;  // routed: matrix m's tiles at tab[m] (null: at m in W)
    uint64_t frag_stride = 0, scale_stride = 0;
    int64_t y_stride = 0;
};

/// Per slot: 2 planes x K/32 x 32 lanes x 16 B of fragments, K/32 x 8 float4 of scales.
uint64_t qact_frag_bytes(int K);
uint64_t qact_scale_bytes(int K);
void quantize_act(const float* x, int T, int K, QAct& a, cudaStream_t st);
/// Slot s reads x + s * x_stride; with swiglu each token row is [gate(K) | up(K)] and silu(gate) * up is quantized.
void quantize_act_batch(const float* x, int T, int K, QAct& a, const int* count, int n_slots, int64_t x_stride,
                        bool swiglu, cudaStream_t st);

uint64_t tiled_iq4xs_bytes(int64_t n_out, int K);
/// IQ4_NL: the codes as tiled IQ4_XS, then each row's fp16 block scales; mmv_iq4nl(_batch) as mmv_iq4xs(_batch).
uint64_t tiled_iq4nl_bytes(int64_t n_out, int K);
void tile_iq4nl(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
/// Reorders an IQ4_XS matrix into the tile layout mmv_iq4xs reads (same bytes).
void tile_iq4xs(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for a tiled W; n_out a multiple of 16.
void mmv_iq4xs(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
/// `rows` is one matrix's row count; the tensor holds the matrices back to back in tile layout.
void mmv_iq4xs_batch(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     cudaStream_t st);
void mmv_iq4nl(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
void mmv_iq4nl_batch(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     cudaStream_t st);
/// The _batch matmuls with each slot on its own tokens only: ntok[slot] of the window's tokens, their indices
/// tok[slot][0..ntok) (16 a slot); outputs at each token's row of the slot, the other rows untouched. Each token's
/// sums are those of the _batch path.
void mmv_iq4xs_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                      const int* ntok, const int* tok, cudaStream_t st);
void mmv_iq4nl_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                      const int* ntok, const int* tok, cudaStream_t st);
void mmv_q8_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                   const int* ntok, const int* tok, cudaStream_t st);
/// Q5_K (tiled as tile_q5k): weights d q - m, the minimums against each token's activation sums.
void mmv_q5k_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                    const int* ntok, const int* tok, cudaStream_t st);
/// Q6_K (tiled as tile_q6k): a scale per row and 16 values.
void mmv_q6k_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                    const int* ntok, const int* tok, cudaStream_t st);

uint64_t tiled_q8_bytes(int64_t n_out, int K);
/// Reorders Q8_0 blocks (fp16 d, 32 int8) of a row-major matrix into the tile layout mmv_q8 reads (same bytes).
void tile_q8(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
/// y[t][o] = W[o] . x[t] for a tiled Q8_0 W; n_out a multiple of 16.
void mmv_q8(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
/// mmv_q8 for two windows of activations, a (16 tokens) to ya and b (up to 16 more) to yb: the same outputs as two
/// calls, the weights read from memory once
void mmv_q8_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                 cudaStream_t st);
/// The same over IQ4_NL tiles (tile_iq4nl).
void mmv_iq4nl_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                    cudaStream_t st);

}  // namespace q4
