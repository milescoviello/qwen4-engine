// The MoE phase of a layer for a window of T <= 16 tokens: the union of the window's experts read once.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "mmv.cuh"

namespace q4 {

constexpr int kExperts = 256, kTopK = 8, kExpertFF = 512, kHidden = 2048;
constexpr int kMats = kExperts + 1;  // the shared expert is matrix 256
constexpr int kMaxSlots = 16 * kTopK + 1;

/// An expert matrix's weight format: its GGUF type.
enum class XFmt : uint8_t { Iq4Xs, Iq4Nl, Q8, Q5K, Q6K };
/// The format of a GGUF type (IQ4_XS, IQ4_NL, Q8_0, Q5_K or Q6_K; others throw) and its bytes per 256 values.
XFmt xfmt_of(int gguf_type);
uint64_t xfmt_block_bytes(XFmt f);
/// The tiled bytes of one routed expert (gate and up in gu, down in dn).
uint64_t expert_bytes(XFmt gu, XFmt dn);

/// router: F32 [257][2048] (row 256 = the shared expert's gate). gate_up: tiled in format gu, 256 x [gate 512 | up
/// 512] rows of 2048. down: in its own format (dn), 256 x [2048] rows of 512. sh_gate_up, sh_down: the shared
/// expert's, in its own format (sh); its slot is the last of a window's (or a chunk's
/// last ones).
struct MoeWeights {
    float* router = nullptr;
    uint8_t* gate_up = nullptr;
    uint8_t* down = nullptr;
    XFmt gu = XFmt::Iq4Xs, dn = XFmt::Iq4Xs;
    uint8_t* sh_gate_up = nullptr;
    uint8_t* sh_down = nullptr;
    XFmt sh = XFmt::Iq4Xs;
    // with experts in host RAM: per expert its gate_up and down tiles (device memory, or pinned host memory the GPU
    // reads over PCIe), in place of the contiguous gate_up and down
    const uint8_t** gu_tab = nullptr;
    const uint8_t** dn_tab = nullptr;
    uint8_t* host = nullptr;   // the pinned host tiles
    uint32_t* hits = nullptr;  // the tokens routed to each expert so far (kExperts counters), when set
};

/// Raw GGUF tensors on the device: gate/up/down_exps (256 stacked), the shared expert's three, both router vectors.
struct MoeRaw {
    const uint8_t *gate, *up, *down, *sh_gate, *sh_up, *sh_down;  // gate and up in gu, down in dn, the shared three
    const float *router, *sh_router;                              // in sh
    XFmt gu = XFmt::Iq4Xs, dn = XFmt::Iq4Xs, sh = XFmt::Iq4Xs;
    const char* cold = nullptr;  // null, or per routed expert 1 to keep it in host RAM (formats Q8_0, Q5_K, Q6_K)
};

MoeWeights moe_prepare(const MoeRaw& raw, cudaStream_t st);
void moe_release(MoeWeights& w);

/// A stream beside the step's, for a decoding window's shared-expert matmuls (they run beside the routed experts'; a
/// prompt chunk keeps them in order, faster there), with the events that fork it from the step's stream and join it
/// back.
struct Side {
    cudaStream_t s = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
};
Side side_create();
void side_free(Side& d);

struct MoeScratch {
    float* logits;  // router partials [4][16][257]
    int* topk;      // [16][8]
    float* topw;    // [16][8]
    int* slot_of;   // [16][8]
    float* shw;     // [16] sigmoid of the shared gate
    int* ids;       // [129] union in id order, then 256
    int* count;     // [2]: the slots, and those before the shared expert's
    int* ntok;      // [129] tokens routed to each slot
    int* tok;       // [129][16] their indices in the window, in order
    float* gu;      // [129][16][1024]
    float* down;    // [129][16][2048]
    QAct x, h;
    Side side;
};

/// The MoE phase of a prompt chunk of up to kMaxChunk tokens: each expert reads its weights once for the tokens routed
/// to it (in slots of up to kSlot), the shared expert for all of them.
constexpr int kMaxChunk = 2048, kSlot = 32;
constexpr int kMaxChunkSlots = kMaxChunk * kTopK / kSlot + kExperts + kMaxChunk / kSlot;
struct MoeChunk {
    uint2* xh;      // the chunk's tokens as fp16 windows (prep_h)
    float* logits;  // router partials [4][kMaxChunk][257]
    int* topk;      // [kMaxChunk][8]
    float *topw, *shw;
    int *mat, *ntok, *tok, *pair;  // per slot its expert, tokens, their chunk indices and output rows (kSlot)
    int* count;                    // [2]: the slots, and those before the shared expert's
    float* out;                    // [token][9][kHidden]: each (token, expert) pair's output, the shared expert last
    QAct q{};                      // with Q4_CHUNK_INT8: the chunk's tokens as int8 (quantize_chunk) for the experts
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
/// The experts of a chunk's slots (mat, ntok, tok; count[0] of max_slots, the shared expert's from count[1]) on its
/// fp16 windows, on the fp16 tensor cores: out[pair[slot][pos]].
void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, const QAct* q, cudaStream_t st);
/// y[t] from the experts' outputs the last moe_forward left in s.
void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st);

}  // namespace q4
