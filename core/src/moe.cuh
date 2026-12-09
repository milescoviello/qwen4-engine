// The MoE phase of a layer for a window of T <= 16 tokens: the union of the window's experts read once.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

constexpr int kExperts = 256, kTopK = 8, kExpertFF = 512, kHidden = 2048;
constexpr int kMats = kExperts + 1;  // the shared expert is matrix 256
constexpr int kMaxSlots = 16 * kTopK + 1;

/// router: F32 [257][2048] (row 256 = the shared expert's gate). gate_up: tiled IQ4_XS, 257 x [gate 512 | up 512]
/// rows of 2048. down: tiled IQ4_XS, 257 x [2048] rows of 512.
struct MoeWeights {
    float* router = nullptr;
    uint8_t* gate_up = nullptr;
    uint8_t* down = nullptr;
};

/// Raw GGUF tensors on the device: gate/up/down_exps (256 stacked), the shared expert's three, both router vectors.
struct MoeRaw {
    const uint8_t *gate, *up, *down, *sh_gate, *sh_up, *sh_down;
    const float *router, *sh_router;
};

MoeWeights moe_prepare(const MoeRaw& raw, cudaStream_t st);
void moe_release(MoeWeights& w);

struct MoeScratch {
    float* logits;  // router partials [4][16][257]
    int* topk;      // [16][8]
    float* topw;    // [16][8]
    int* slot_of;   // [16][8]
    float* shw;     // [16] sigmoid of the shared gate
    int* ids;       // [129] union in id order, then 256
    int* count;
    float* gu;    // [129][16][1024]
    float* down;  // [129][16][2048]
    QAct x, h;
};

MoeScratch moe_alloc();
void moe_free(MoeScratch& s);
/// y[t] = sum over the token's 8 experts of w * expert(x[t]) + sigmoid(gate . x[t]) * shared(x[t]).
/// With y null the experts' outputs stay in s for moe_combine (or a fused consumer, see HcMoeSum).
void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st);
/// y[t] from the experts' outputs the last moe_forward left in s.
void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st);

}  // namespace q4
