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
    int slots = 1;
    int max_ctx = 2048;
    int aux_ctx = 0, aux_vram = 0;  // 0: as the first session
    // every cell is in pinned host memory too, so a session's VRAM can move to another; closed until layout()
    bool resizable = false;
    int vram_cells = 0;  // 0: all of them
    std::vector<int> taps;
    int expert_vram_mib = 0;  // 0: every expert; the next four act only above it
    std::string expert_profile;
    int prefill_chunks = 1;
    bool adapt_experts = false;
    int cpu_experts = 0;
    bool count_experts = false;
    // off, a row's rounding past 2,048 positions depends on the rows beside it, so drafted and batched decoding can
    // differ from a token at a time (#153)
    bool row_attention = false;
};

void engine_options_from_env(EngineOptions& o);

struct DeviceTable {
    const uint8_t* data = nullptr;
    int type = 0;
    uint64_t row_bytes = 0;
};

class Engine {
public:
    explicit Engine(const EngineOptions& o);
    ~Engine();
    void forward(const int32_t* tokens, int T, float* logits);
    void forward_device(const int32_t* tokens, int T);
    /// The recurrent states stay as they were before the window until accept().
    void verify(const int32_t* tokens, int T);
    /// Builds the step graphs before a timed run; a layout drops them again.
    void warm();
    void accept(int n);
    /// A hint: the step reads the rows either way.
    void prefetch_rows(int session, const int32_t* tokens, int n);
    /// The step's rows are the windows in session order, at most 16 in all; T[s] 0 leaves session s out.
    void step_batch(const int32_t* const* tokens, const int* T, bool verify);
    /// n[s] is 1 to T[s], or 0 where session s did not run.
    void accept_batch(const int* n);
    /// Waits for the step, as argmax does.
    void topn(float* vals, int32_t* ids);
    /// K/V and pooled keys are kept by position, so a checkpoint needs no copy of them.
    void save(int slot, int id);
    void restore(int slot, int id);
    /// Drops dst's own checkpoints. Src must not have gone back before the checkpoint.
    void copy_session(int src, int id, int dst);
    void park(int slot, const std::vector<int>& ids, const std::string& path);
    /// Drops the slot's own checkpoints; ids[i] names the file's i-th, -1 leaves it out.
    std::vector<int32_t> unpark(int slot, const std::vector<int>& ids, const std::string& path, int upto);
    int checkpoint_position(int slot, int id) const;
    void argmax(int32_t* out);
    const float* taps() const;
    /// n is a multiple of 16. Afterwards argmax and topn give the chunk's last 16 rows alone.
    void prefill_chunk(int slot, const int32_t* tokens, int n);
    static constexpr int kChunk = 512, kMinChunk = 128;
    /// Below kMinChunk 16-token steps are as fast: a chunk reads most experts whatever its size.
    static constexpr int chunk_size(size_t left) {
        return left < (size_t)kMinChunk ? 0 : (int)std::min<size_t>(kChunk, left / 64 * 64);
    }
    const float* chunk_taps() const;
    /// The same bits as prefill_chunk over the group's chunks in turn, but a layer at a time over all of them, so each
    /// layer's host experts cross the bus once. n is a group_size.
    void prefill_group(int slot, const int32_t* tokens, int n);
    int group_chunks() const;
    /// A group reads the host experts once whatever its size, so a prompt's tail rides one down to kMinChunk; every
    /// chunk of it but the last is kChunk tokens.
    static constexpr int group_size(size_t left, int chunks) {
        const int n = (int)(std::min<size_t>(left, (size_t)chunks * kChunk) / 16 * 16);
        return n < kMinChunk ? 0 : n;
    }
    cudaStream_t stream() const;
    DeviceTable token_embedding() const;
    /// Waits for the step.
    float last_gpu_ms() const;
    double ple_host_ms() const;
    /// Once everything else on the GPU is loaded, before the first step. Load with vram_cells kMinVramCells for it, so
    /// nothing larger is held before.
    void fit_vram(uint64_t keep_free, int up_to);
    static constexpr int kMinVramCells = 544;  // a prompt chunk and two windows
    /// Resizable engines, between steps, after fit_vram. cells[s] 0 closes session s and drops its checkpoints; a
    /// session may not have read past its new size. The steps' graphs are captured again.
    void layout(const int* cells, const bool* hot);
    /// A drafter's VRAM for each open session, which the K/V must leave free.
    void set_session_extra(uint64_t bytes);
    int vram_cells(int slot = 0) const;
    int session_ctx(int slot) const;
    uint64_t cell_host_bytes() const;
    /// Prompt chunks count too; waits for the step.
    std::vector<uint32_t> expert_hits() const;
    /// q4_expert_tiers' values.
    std::vector<uint8_t> expert_tiers() const;
    /// Between steps only.
    int adapt_experts(int max_swaps);
    /// Decoding's windows alone, as prompt chunks read almost every expert; needs count_experts.
    std::vector<uint64_t> expert_counts() const;
    int n_vocab() const;
    int pos(int slot = 0) const;
    void reset();
    /// Drops the slot's checkpoints too.
    void reset(int slot);

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
