// The hyper-connection mix as one cooperative kernel with two grid barriers: the down/inject projection (BF16) of
// res * norm beside the per-(token, stream) inverse RMS, which scales each stream's partial sums in the ordered
// reduction with silu, then the up projection with the stream mix as its epilogue.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace q4 {

struct HcScratch {
    float* rinv = nullptr;  // [16][4]
    float* part = nullptr;  // [K chunk][16][rows]
    uint4* lf = nullptr;    // silu(lo / 4) as bf16 fragments
};

/// A projection the mix runs first: y = w . x over the window (w tiled IQ4_XS, 2048 rows of K; x its int8 input),
/// added into the streams as res[t][s][i] += 2 sigmoid(inj[t][s] / 4) y[t][i] (inj rows of inj_stride).
struct HcProj {
    const uint8_t* w = nullptr;
    int K = 0;
    const uint4* frag = nullptr;
    const float4* scale = nullptr;
    const float* inj = nullptr;
    int inj_stride = 0;
};

HcScratch hc_alloc();
void hc_free(HcScratch& s);
/// lo_inj[t][0..rows) = [silu(lo / 4) | inject logits], mixed[t][i] = mean_s xn[t][s][i] sigmoid(up . lo)[t][s][i];
/// down has 256 rows plus 4 inject rows in the layers, 256 in the final mixer. With proj, the projection first (see
/// HcProj).
void hc_mix(float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T, HcScratch& s,
            float* lo_inj, float* mixed, const HcProj* proj, cudaStream_t st);

}  // namespace q4
