// The hyper-connection mix as one cooperative kernel with two grid barriers: the down/inject projection (BF16) of
// res * norm beside the per-(token, stream) inverse RMS, which scales each stream's partial sums in the ordered
// reduction with silu, then the up projection with the stream mix as its epilogue.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmb.cuh"
#include "mmv.cuh"

namespace q4 {

struct HcScratch {
    float* rinv = nullptr;  // [16][4]
    float* part = nullptr;  // [K chunk][16][rows]
    uint4* lf = nullptr;
};

HcScratch hc_alloc();
void hc_free(HcScratch& s);
/// lo_inj[t][0..rows) = [silu(lo / 4) | inject logits], mixed[t][i] = mean_s xn[t][s][i] sigmoid(up . lo)[t][s][i];
/// down has 256 rows plus 4 inject rows in the layers, 256 in the final mixer. With qa / ba, mixed is also written as
/// the input of the int8 / BF16 matmul kernels (as quantize_act / prep_bf16 would make it).
void hc_mix(const float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T,
            HcScratch& s, float* lo_inj, float* mixed, QAct* qa, BAct* ba, cudaStream_t st);

}  // namespace q4
