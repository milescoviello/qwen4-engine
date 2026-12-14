// The MoE phase of a layer for a window of T <= 16 tokens: the union of the window's experts read once.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "mmv.cuh"

namespace q4 {

constexpr int kExperts = 256, kTopK = 8, kExpertFF = 512, kHidden = 2048;
constexpr int kMats = kExperts + 1;  // the shared expert is matrix 256
constexpr int kMaxSlots = 16 * kTopK + 1;

/// router: F32 [257][2048] (row 256 = the shared expert's gate). gate_up: tiled IQ4_XS or IQ4_NL (nl), 257 x
/// [gate 512 | up 512] rows of 2048. down: the same, 257 x [2048] rows of 512. With some experts in host memory,
/// gate_up and down hold the ones in VRAM and gu_at / dn_at (device tables, null otherwise) give every matrix's
/// address, in VRAM or in the pinned, mapped host block, and in_host (device, per matrix) which of them are in it.
/// With a staging buffer, gu_stage / dn_stage are the same tables with the host block's experts at their place in a
/// VRAM copy of it (a prompt group copies host_bytes there once for all its chunks).
struct MoeHome;
struct MoeWeights {
    std::shared_ptr<MoeHome> home;  // where each placed matrix is (moe_swap moves them), null when all are in VRAM
    float* router = nullptr;
    uint8_t* gate_up = nullptr;
    uint8_t* down = nullptr;
    const uint8_t* const* gu_at = nullptr;
    const uint8_t* const* dn_at = nullptr;
    const uint8_t* const* gu_stage = nullptr;
    const uint8_t* const* dn_stage = nullptr;
    const uint8_t* in_host = nullptr;
    uint8_t* host_mem = nullptr;
    uint64_t host_bytes = 0;
    bool nl = false;
};

/// Raw GGUF tensors on the device: gate/up/down_exps (256 stacked), the shared expert's three, both router vectors.
struct MoeRaw {
    const uint8_t *gate, *up, *down, *sh_gate, *sh_up, *sh_down;  // all IQ4_XS, or all IQ4_NL (nl)
    const float *router, *sh_router;
    bool nl = false;
};

/// in_vram[e] for each routed expert: kept in VRAM, or in pinned host memory the kernels read over PCIe (the shared
/// expert stays in VRAM). Null: all in VRAM. With staging (VRAM for the layer's host block) the stage tables too.
MoeWeights moe_prepare(const MoeRaw& raw, cudaStream_t st, const bool* in_vram = nullptr, uint8_t* staging = nullptr);
/// The same weights reading the host block's experts from the staging buffer (after a copy of host_bytes there).
MoeWeights moe_staged(const MoeWeights& w);
/// Placed weights: whether routed expert e is in VRAM.
bool moe_in_vram(const MoeWeights& w, int e);
/// Placed weights: expert a (in VRAM) and expert b (in host memory) trade places, on st (no step may read them
/// meanwhile); the device tables change at moe_commit.
void moe_swap(MoeWeights& w, int a, int b, cudaStream_t st);
void moe_commit(MoeWeights& w, cudaStream_t st);
/// Placed weights: expert e (in host memory) is also copied to VRAM at slot (moe_expert_bytes: gate/up, then down)
/// and read there until moe_unloan puts its tables back on the host copy; the device tables change at moe_commit.
void moe_loan(MoeWeights& w, int e, uint8_t* slot, cudaStream_t st);
void moe_unloan(MoeWeights& w, int e);
bool moe_loaned(const MoeWeights& w, int e);
void moe_release(MoeWeights& w);
/// VRAM bytes of one routed expert (gate, up and down) as moe_prepare keeps it.
uint64_t moe_expert_bytes(bool nl);
/// counts[e] += how often the n tokens' top-k lists (topk, [n][8]) name expert e.
void moe_count(const int* topk, int n, unsigned long long* counts, cudaStream_t st);

struct CpuExperts;
struct CpuIo;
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
    cudaStream_t side;          // the host pass of the experts in host memory, beside the VRAM pass
    cudaEvent_t fork, join[2];  // around it
    // with moe_use_cpu: the host passes on the CPU (gate/up, then down), through pinned, mapped io
    CpuExperts* cpu = nullptr;
    CpuIo* io[2] = {};
    uint32_t* seq = nullptr;  // [2] (device): each pass's last seq
};

/// The MoE phase of a prompt chunk of up to kMaxChunk tokens (or of adjacent chunks, up to the cap it was allocated
/// for): each expert reads its weights once for the tokens routed to it (in slots of up to 16), the shared expert for
/// all of them.
constexpr int kMaxChunk = 512;
constexpr int kMaxChunkSlots = kMaxChunk * kTopK / 16 + kExperts + kMaxChunk / 16;
/// slots for n tokens
constexpr int chunk_slots(int n) {
    return n * kTopK / 16 + kExperts + n / 16;
}
struct MoeChunk {
    int cap;        // tokens a call (a multiple of kMaxChunk)
    uint2* xh;      // the chunk's tokens as fp16 windows (prep_h)
    float* logits;  // router partials [4][kMaxChunk][257]
    int* topk;      // [kMaxChunk][8]
    float *topw, *shw;
    int *mat, *ntok, *tok, *pair, *count;  // per slot its expert, tokens, their chunk indices and output rows
    float* out;  // [token][9][kHidden]: each (token, expert) pair's output, the shared expert last
    uint2* act;  // without thread-block clusters (below sm_90): each slot's down activations between two launches
};
/// cap tokens a call; past the first kMaxChunk only runs of chunks use the buffers (moe_chunk_tail lists those parts)
MoeChunk moe_chunk_alloc(int cap = kMaxChunk);
void moe_chunk_free(MoeChunk& s);
/// the parts of s only calls of more than kMaxChunk tokens use: {address, bytes} each
std::vector<std::pair<void*, uint64_t>> moe_chunk_tail(const MoeChunk& s);
/// y[t] for the n tokens x[t] (up to s.cap), as moe_forward and moe_combine give a window's up to rounding (fp16
/// experts); the router runs kMaxChunk tokens at a time.
void moe_forward_chunk(const MoeWeights& w, const float* x, int n, MoeChunk& s, float* y, cudaStream_t st);

MoeScratch moe_alloc();
void moe_free(MoeScratch& s);
/// The host passes of moe_forward on threads CPU workers instead of the GPU (the same bits; see cpuexp.hpp). Throws
/// when the CPU lacks AVX2, FMA, F16C or AVX-VNNI.
void moe_use_cpu(MoeScratch& s, int threads);
/// y[t] = sum over the token's 8 experts of w * expert(x[t]) + sigmoid(gate . x[t]) * shared(x[t]).
/// With y null the experts' outputs stay in s for moe_combine (or a fused consumer, see HcMoeSum).
void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st);
/// The experts of a chunk's slots (mat, ntok, tok; *count of max_slots) on its fp16 windows, on the fp16 tensor cores:
/// out[pair[slot][pos]]. With act (max_slots x experts_act_bytes) the two halves run as two launches, for GPUs
/// without thread-block clusters.
void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, uint2* act, cudaStream_t st);
uint64_t experts_act_bytes();
/// y[t] from the experts' outputs the last moe_forward left in s.
void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st);

}  // namespace q4
