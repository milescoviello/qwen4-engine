// The fast decode path: every matmul on the tensor-core kernels, the rest as batched ops, over a window of up to 16
// tokens at a time.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

struct EngineOptions {
    std::string gguf;
    int slots = 1;  // sessions (1 to 4) a step can batch; max_ctx and vram_cells are per session
    int max_ctx = 2048;
    // cells of every session after the first (0: max_ctx): a short one serves side requests beside a long conversation
    // without the long one's indexer keys and scratch
    int aux_ctx = 0;
    // K/V cells each QSA layer keeps in VRAM (the newest; at least 2 MAXQT); the rest are read from pinned host memory,
    // pinned as each session grows.
    // 0 or max_ctx and more: all of them in VRAM
    int vram_cells = 0;
    std::vector<int> taps;  // layers whose attention input (the mixed streams) each step copies out, see taps()
    // VRAM for routed experts on a card that cannot hold them all: the most routed by expert_profile (place.hpp) stay,
    // the rest are read from pinned host memory over PCIe. 0: every expert in VRAM
    int expert_vram_mib = 0;
    std::string expert_profile;
    // with experts in host memory: a prompt's full chunks run this many at a time a layer at a time (prefill_group),
    // each layer's host experts copied to VRAM once for all of them
    int prefill_chunks = 1;
    // with experts in host memory: adapt_experts() moves the experts decode rounds use most into VRAM
    bool adapt_experts = false;
    bool count_experts = false;  // count each layer's experts routed in decode windows, see expert_counts()
    // with experts in host memory: the decode steps' matmuls of those experts on this many CPU threads (from RAM,
    // beside the GPU's VRAM pass) instead of the GPU over PCIe; the same bits (moe_use_cpu). 0: on the GPU
    int cpu_experts = 0;
    // attention a row at a time over its own pools (op_attention_tok) instead of over the window's union: a quarter
    // or so of the work past 2048 positions, the rounding a row's own. 1: prompt chunks, 2: decode steps as well
    int attn_tok = 0;
};

/// expert_vram_mib, expert_profile, prefill_chunks, adapt_experts, aux_ctx, cpu_experts and attn_tok from
/// Q4_EXPERT_VRAM_MIB, Q4_EXPERT_PROFILE, Q4_PREFILL_CHUNKS, Q4_EXPERT_ADAPT, Q4_AUX_CTX, Q4_CPU_EXPERTS and
/// Q4_ATTN_TOK where set.
void expert_options_from_env(EngineOptions& o);

/// A table of rows on the device: GGUF row type and bytes per row.
struct DeviceTable {
    const uint8_t* data = nullptr;
    int type = 0;
    uint64_t row_bytes = 0;
};

class Engine {
public:
    explicit Engine(const EngineOptions& o);
    ~Engine();
    /// Runs the window tokens[0..T) at positions pos()..pos()+T-1 and writes T x n_vocab logits to host `logits`.
    void forward(const int32_t* tokens, int T, float* logits);
    /// The same without copying logits back (for timing); the logits stay on the device.
    void forward_device(const int32_t* tokens, int T);
    /// Like forward_device, but the window is a guess: the recurrent states stay as they were before it until accept().
    void verify(const int32_t* tokens, int T);
    /// After verify: keeps the window's first n tokens (1 <= n <= T) and drops the rest.
    void accept(int n);
    /// A batched step: session s runs tokens[s][0..T[s]) after its earlier tokens (T[s] 0: not in this step), as the
    /// step's rows in session order, at most 16 in all. With verify the windows are guesses until accept_batch().
    /// forward_device, verify and accept are this for session 0 alone.
    void step_batch(const int32_t* const* tokens, const int* T, bool verify);
    /// After a verified batched step: session s keeps the first n[s] tokens of its window (1 <= n[s] <= T[s]; 0 where
    /// it did not run).
    void accept_batch(const int* n);
    /// The 32 largest logits of each row of the last step, largest first, to host vals and ids ([row][32]); waits.
    void topn(float* vals, int32_t* ids);
    /// Checkpoint `id` of session `slot`: its recurrent states, PLE history and raw indexer keys at its position, in
    /// device memory until saved over (K/V and pooled keys are kept by position and need no copy).
    void save(int slot, int id);
    /// Session `slot` back to checkpoint `id` (its later cells are written again as it goes on).
    void restore(int slot, int id);
    /// The argmax of each row of the last step's logits, to host `out` (one per row); waits for the step.
    void argmax(int32_t* out);
    /// The last step's taps ([T][taps][2048], device): the attention input of each layer in EngineOptions::taps.
    const float* taps() const;
    /// Session `slot` reads n prompt tokens (a multiple of 16, up to kChunk) a layer at a time (each expert read once
    /// for the tokens routed to it). Afterwards argmax/topn give the chunk's last 16 rows (the last is its last
    /// token's) and chunk_taps() the taps of all its rows ([n][taps][2048]).
    void prefill_chunk(int slot, const int32_t* tokens, int n);
    static constexpr int kChunk = 512, kMinChunk = 128;
    /// The chunk to read of `left` prompt tokens: up to kChunk, a multiple of 64; 0 below kMinChunk (16-token steps
    /// are as fast there: a chunk reads most experts whatever its size).
    static constexpr int chunk_size(size_t left) {
        return left < (size_t)kMinChunk ? 0 : (int)std::min<size_t>(kChunk, left / 64 * 64);
    }
    const float* chunk_taps() const;
    /// n tokens (group_plan, with the same snapshot points) as one prompt group: the same results as prefill_chunk
    /// over its chunks in turn. Afterwards argmax/topn give the last chunk's last 16 rows, group_taps(r) the taps of
    /// its rows from r on (r a multiple of 16). At each snapshot point snaps[i] checkpoint ids[i] is taken, as save()
    /// would at the group's start + snaps[i], without waiting. group_chunks() is the most chunks a group takes (1: no
    /// groups, without experts in host memory).
    void prefill_group(int slot, const int32_t* tokens, int n, const int* snaps = nullptr, const int* ids = nullptr,
                       int ns = 0);
    int group_chunks() const;
    const float* group_taps(int row) const;
    /// The n tokens that follow session `slot`'s position (after the group just launched): the next prefill_group of
    /// them finds their PLE rows gathered, on a thread while that group runs.
    void prestage_group(int slot, const int32_t* tokens, int n);
    /// The tokens of `left` a prompt group of `chunks` chunks' room reads, a multiple of 16 (0 below kMinChunk:
    /// 16-token steps then; a group reads the host experts once whatever its size), and into starts (chunks + ns + 1)
    /// its chunks' starts and end: whole chunks, one holding a snapshot point split there. snaps[0..ns) ascend,
    /// multiples of 16 past 0, up to 8.
    static int group_plan(size_t left, int chunks, const int* snaps = nullptr, int ns = 0, int* starts = nullptr);
    static int group_size(size_t left, int chunks) { return group_plan(left, chunks); }
    /// The stream the engine's steps run on (for ordering other work against them).
    cudaStream_t stream() const;
    /// The token embedding on the device (a drafter shares it).
    DeviceTable token_embedding() const;
    /// GPU time of the last step's two graphs, without the host work before and between them (waits for the step).
    float last_gpu_ms() const;
    /// As many K/V cells in VRAM as leave keep_free bytes of it free, up to up_to (the rest in pinned host memory),
    /// sized once everything else on the GPU is loaded; before the first step. Load with vram_cells kMinVramCells for
    /// it, so nothing larger is held before.
    void fit_vram(uint64_t keep_free, int up_to);
    static constexpr int kMinVramCells = 544;  // a prompt chunk and two windows
    /// The K/V cells a session keeps in VRAM.
    int vram_cells() const;
    /// With adapt_experts: each layer's experts in host memory that decode rounds have used clearly more of late (a
    /// decaying count) than ones in VRAM trade places with them, at most max_swaps; between steps. Returns the swaps.
    int adapt_experts(int max_swaps);
    /// With count_experts: how often each (layer, expert) was routed in decode windows since load (prompt chunks
    /// read almost every expert, so placement serves the windows), [layer][256]; waits.
    std::vector<uint64_t> expert_counts() const;
    int n_vocab() const;
    /// The cells session slot holds (max_ctx, or aux_ctx after the first).
    int session_ctx(int slot) const;
    int pos(int slot = 0) const;
    /// Every session back to position 0 with its states cleared.
    void reset();
    /// Session `slot` back to position 0, its states cleared and its checkpoints dropped.
    void reset(int slot);

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
