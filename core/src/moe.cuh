// The MoE phase of a layer for a window of T <= 16 tokens: the union of the window's experts read once.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

constexpr int kExperts = 256, kTopK = 8, kExpertFF = 512, kHidden = 2048;
constexpr int kMats = kExperts + 1;  // the shared expert is matrix 256
constexpr int kMaxSlots = 16 * kTopK + 1;

/// router: F32 [257][2048] (row 256 = the shared expert's gate). gate_up: tiled IQ4_XS or IQ4_NL (nl), 257 x
/// [gate 512 | up 512] rows of 2048. down: the same, 257 x [2048] rows of 512.
struct MoeWeights {
    float* router = nullptr;
    uint8_t* gate_up = nullptr;
    uint8_t* down = nullptr;
    bool nl = false;
    uint32_t* hits = nullptr;  // the tokens routed to each expert so far (kExperts counters), when set
};

/// Raw GGUF tensors on the device: gate/up/down_exps (256 stacked), the shared expert's three, both router vectors.
struct MoeRaw {
    const uint8_t *gate, *up, *down, *sh_gate, *sh_up, *sh_down;  // all IQ4_XS, or all IQ4_NL (nl)
    const float *router, *sh_router;
    bool nl = false;
};

MoeWeights moe_prepare(const MoeRaw& raw, cudaStream_t st);
void moe_release(MoeWeights& w);

struct MoeScratch {
    float* logits;  // router partials [4][16][257]
    int* topk;      // [16][8]
    float* topw;    // [16][8]
    int* slot_of;   // [16][8]: the (token, k)'s slot * 16 + its row there
    int* ntok;      // [129] each slot's tokens
    int* rows;      // [129][16] each slot's tokens in order
    float* shw;     // [16] sigmoid of the shared gate
    int* ids;       // [129] union in id order, then 256
    int* count;
    float* gu;    // [129][16][1024]: a slot's rows in its token order
    float* down;  // [129][16][2048]
    QAct x, h;    // per slot
};

/// The MoE phase of a prompt chunk of up to kMaxChunk tokens: each expert reads its weights once for the tokens routed
/// to it (in slots of up to 16), the shared expert for all of them.
constexpr int kMaxChunk = 512;
constexpr int kMaxChunkSlots = kMaxChunk * kTopK / 16 + kExperts + kMaxChunk / 16;
struct MoeChunk {
    uint2* xh;      // the chunk's tokens as fp16 windows (prep_h)
    float* logits;  // router partials [4][kMaxChunk][257]
    int* topk;      // [kMaxChunk][8]
    float *topw, *shw;
    int *mat, *ntok, *tok, *pair, *count;  // per slot its expert, tokens, their chunk indices and output rows
    float* out;  // [token][9][kHidden]: each (token, expert) pair's output, the shared expert last
};
MoeChunk moe_chunk_alloc();
void moe_chunk_free(MoeChunk& s);
/// y[t] for the chunk's n tokens x[t], as moe_forward and moe_combine give a window's up to rounding (fp16 experts).
void moe_forward_chunk(const MoeWeights& w, const float* x, int n, MoeChunk& s, float* y, cudaStream_t st);

MoeScratch moe_alloc();
void moe_free(MoeScratch& s);
/// y[t] = sum over the token's 8 experts of w * expert(x[t]) + sigmoid(gate . x[t]) * shared(x[t]).
/// With y null the experts' outputs stay in s for moe_combine (or a fused consumer, see HcMoeSum).
void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st);
/// The experts of a chunk's slots (mat, ntok, tok; *count of max_slots) on its fp16 windows, on the fp16 tensor cores:
/// out[pair[slot][pos]].
void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, cudaStream_t st);
/// y[t] from the experts' outputs the last moe_forward left in s.
void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st);

}  // namespace q4
