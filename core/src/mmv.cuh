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

/// The host pass runs on a stream of its own with a small grid: fewer readers keep PCIe near its peak.
struct MmvBatch {
    const int* ids = nullptr;
    const int* count = nullptr;
    uint64_t frag_stride = 0, scale_stride = 0;
    int64_t y_stride = 0;
    const uint8_t* const* at = nullptr;
    const uint8_t* host = nullptr;
    int pass = 0;
};
constexpr int kVramPass = 1, kHostPass = 2;

uint64_t qact_frag_bytes(int K);
uint64_t qact_scale_bytes(int K);
void quantize_act(const float* x, int T, int K, QAct& a, cudaStream_t st);
void quantize_act_batch(const float* x, int T, int K, QAct& a, const int* count, int n_slots, int64_t x_stride,
                        bool swiglu, cudaStream_t st);

uint64_t tiled_iq4xs_bytes(int64_t n_out, int K);
uint64_t tiled_iq4nl_bytes(int64_t n_out, int K);
void tile_iq4nl(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
void tile_iq4xs(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
void mmv_iq4xs(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
void mmv_iq4xs_batch(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     cudaStream_t st);
void mmv_iq4nl(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
void mmv_iq4nl_batch(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                     cudaStream_t st);
void mmv_iq4xs_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                      const int* ntok, const int* tok, cudaStream_t st);
void mmv_iq4nl_routed(const uint8_t* W, int64_t rows, int K, const QAct& a, float* y, const MmvBatch& b, int n_slots,
                      const int* ntok, const int* tok, cudaStream_t st);

uint64_t tiled_q8_bytes(int64_t n_out, int K);
void tile_q8(const uint8_t* src, int64_t n_out, int K, uint8_t* dst, cudaStream_t st);
void mmv_q8(const uint8_t* W, int64_t n_out, int K, const QAct& a, float* y, cudaStream_t st);
void mmv_q8_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                 cudaStream_t st);
void mmv_iq4nl_pair(const uint8_t* W, int64_t n_out, int K, const QAct& a, const QAct& b, float* ya, float* yb,
                    cudaStream_t st);

}  // namespace q4
