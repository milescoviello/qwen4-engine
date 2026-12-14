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

/// A projection the mix runs first: y = w . x over the window (w tiled IQ4_XS, or IQ4_NL with nl; 2048 rows of K; x its
/// int8 input),
/// added into the streams as res[t][s][i] += 2 sigmoid(inj[t][s] / 4) y[t][i] (inj rows of inj_stride).
struct HcProj {
    const uint8_t* w = nullptr;
    int K = 0;
    const uint4* frag = nullptr;
    const float4* scale = nullptr;
    const float* inj = nullptr;
    int inj_stride = 0;
    bool nl = false;
};

/// The MoE phase's last sum the mix runs first instead: y[t] = sum_k topw[t][k] down[slot_of[t][k]][t] + shw[t]
/// down[*count - 1][t] (down: per slot 16 token rows of 2048), added into the streams like HcProj's y.
struct HcMoeSum {
    const float* down = nullptr;
    const float* topw = nullptr;
    const int* slot_of = nullptr;
    const float* shw = nullptr;
    const int* count = nullptr;
    const float* inj = nullptr;
    int inj_stride = 0;
};

HcScratch hc_alloc();
void hc_free(HcScratch& s);
/// lo_inj[t][0..rows) = [silu(lo / 4) | inject logits], mixed[t][i] = mean_s xn[t][s][i] sigmoid(up . lo)[t][s][i];
/// down has 256 rows plus 4 inject rows in the layers, 256 in the final mixer. With proj, the projection first (see
/// HcProj).
void hc_mix(float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T, HcScratch& s,
            float* lo_inj, float* mixed, const HcProj* proj, const HcMoeSum* moe, const void* next, size_t next_bytes,
            cudaStream_t st);

/// Scratch of hc_mix_chunk for up to max_tokens tokens.
struct HcChunkScratch {
    float* rinv = nullptr;
    float* part = nullptr;
    uint4* lf = nullptr;
    int max_tokens = 0;
};
HcChunkScratch hc_chunk_alloc(int max_tokens);
void hc_chunk_free(HcChunkScratch& s);
/// hc_mix (no projection, no MoE sum) over a prompt chunk of T tokens (a multiple of 16), each weight read once: the
/// same numbers as hc_mix over each 16-token window.
void hc_mix_chunk(const float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T,
                  HcChunkScratch& s, float* lo_inj, float* mixed, cudaStream_t st);

}  // namespace q4
