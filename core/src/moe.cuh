#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "mmv.cuh"

namespace q4 {

constexpr int kExperts = 256, kTopK = 8, kExpertFF = 512, kHidden = 2048;
constexpr int kMats = kExperts + 1;
constexpr int kMaxSlots = 16 * kTopK + 1;

struct MoeHome;
struct MoeWeights {
    std::shared_ptr<MoeHome> home;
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
    uint32_t* hits = nullptr;
};

struct MoeRaw {
    const uint8_t *gate, *up, *down, *sh_gate, *sh_up, *sh_down;
    const float *router, *sh_router;
    bool nl = false;
};

MoeWeights moe_prepare(const MoeRaw& raw, cudaStream_t st, const bool* in_vram = nullptr, uint8_t* staging = nullptr);
MoeWeights moe_staged(const MoeWeights& w);
bool moe_in_vram(const MoeWeights& w, int e);
/// No step may read a or b meanwhile; the device tables change at moe_commit.
void moe_swap(MoeWeights& w, int a, int b, cudaStream_t st);
void moe_commit(MoeWeights& w, cudaStream_t st);
/// The host copy stays; the device tables change at moe_commit.
void moe_loan(MoeWeights& w, int e, uint8_t* slot, cudaStream_t st);
void moe_unloan(MoeWeights& w, int e);
bool moe_loaned(const MoeWeights& w, int e);
void moe_release(MoeWeights& w);
uint64_t moe_expert_bytes(bool nl);
void moe_count(const int* topk, int n, unsigned long long* counts, cudaStream_t st);

struct CpuExperts;
struct CpuIo;
struct MoeScratch {
    float* logits;
    int* topk;
    float* topw;
    int* slot_of;
    float* shw;
    int* ids;
    int* count;
    int* ntok;
    int* tok;
    float* gu;
    float* down;
    QAct x, h;
    cudaStream_t side;
    cudaEvent_t fork, join[2];
    CpuExperts* cpu = nullptr;
    CpuIo* io[2] = {};
    uint32_t* seq = nullptr;
};

constexpr int kMaxChunk = 512, kSlot = 32;
constexpr int chunk_slots(int tokens) {
    return tokens * kTopK / kSlot + kExperts + tokens / kSlot;
}
constexpr int kMaxChunkSlots = chunk_slots(kMaxChunk);
struct MoeChunk {
    int cap;
    uint2* xh;
    float* logits;
    int* topk;
    float *topw, *shw;
    int *mat, *ntok, *tok, *pair, *count;
    float* out;
    uint2* act;  // GPUs before sm_90 only
};
MoeChunk moe_chunk_alloc(int cap = kMaxChunk);
void moe_chunk_free(MoeChunk& s);
std::vector<std::pair<void*, uint64_t>> moe_chunk_tail(const MoeChunk& s);
void moe_forward_chunk(const MoeWeights& w, const float* x, int n, MoeChunk& s, float* y, cudaStream_t st);

MoeScratch moe_alloc();
void moe_free(MoeScratch& s);
void moe_use_cpu(MoeScratch& s, int threads);
void moe_forward(const MoeWeights& w, const float* x, int T, MoeScratch& s, float* y, cudaStream_t st);
void experts_chunk(const MoeWeights& w, const uint2* xh, const int* mat, const int* count, const int* ntok,
                   const int* tok, const int* pair, int max_slots, float* out, uint2* act, cudaStream_t st);
uint64_t experts_act_bytes();
void moe_combine(const MoeScratch& s, int T, float* y, cudaStream_t st);

}  // namespace q4
