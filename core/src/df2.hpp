// The DFlash2 block drafter: 5 small layers that read hidden rows of the target (its taps) and propose the next 7
// tokens in one pass over a block of 8 (the newest target token + 7 mask tokens).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace q4 {

/// What the drafter borrows from the target: its token embedding (on the device) and its output head (rows gathered
/// from the GGUF for the draft vocabulary).
struct DrafterTarget {
    const uint8_t* embd = nullptr;
    int embd_type = 0;
    uint64_t embd_row_bytes = 0;
    const GgufFile* gguf = nullptr;
    std::string vocab_file;  // int32 token ids: the head rows the drafter scores
    // or the target's whole output head as tiled Q8_0 on the device (head_rows rows, every token a candidate)
    const uint8_t* head_q8 = nullptr;
    int head_rows = 0;
};

/// How a draft's tokens are chosen: seed 0 the selector's best (greedy), else a draw from its scores' softmax at this
/// temperature, cut to the top-k and top-p (as the target's sampling), with a hash of the seed.
struct DraftSampling {
    float temperature = 0.0f, top_p = 1.0f;
    int top_k = 16;
    uint32_t seed = 0;
};
/// A draft's distributions, for speculative sampling: q of each of its ND drafts and each draft row's 16 candidates
/// with their q.
template <int ND>
struct DraftQT {
    float of[ND];
    int32_t tok[ND][16];
    float q[ND][16];
    int32_t best[ND];  // the greedy walk's drafts and their probs: what does not depend on the draws
    float best_p[ND];
};
using DraftQ = DraftQT<7>;

class Drafter {
public:
    static constexpr int kBlock = 8, kDrafts = kBlock - 1, kMaxRows = 16, kMaxSessions = 4;
    static_assert(kDrafts == 7, "DraftQ holds 7 drafts");
    /// The weights once; a K/V ring and a draft's outputs per session (1 to kMaxSessions).
    Drafter(const std::string& pack, const DrafterTarget& target, int sessions = 1);
    ~Drafter();
    /// The target layers whose attention input (the mixed streams) a tap row holds, in tap order.
    const std::vector<int>& tap_layers() const;
    /// Rows [0, n) of taps ([row][tap][2048] floats, device) at positions pos0.. into each layer's K/V ring of
    /// session `slot`; n <= 16. Runs after the work queued on st so far, and st's later work waits for it.
    void context(const float* taps, int n, int pos0, cudaStream_t st, int slot = 0);
    /// Every graph of the open sessions built now (context steps of 1 to 16 rows, drafts of 1 to the sessions), so
    /// that later calls do not build theirs: before a timed run.
    void warm();
    /// The block after `anchor` (the session's newest target token, at position s), after the drafter's earlier work
    /// only: kDrafts tokens and the selector's probability of each.
    void draft(int anchor, int s, int slot = 0);
    /// One draft of G sessions' blocks together (session slots[g] after anchors[g] at position s[g]), the weights read
    /// once for all of them; read() then gives each session's drafts.
    void draft_batch(const int* slots, const int* anchors, const int* s, int G,
                     const DraftSampling* sampling = nullptr);
    /// Waits for the drafter's work and copies the session's last draft (kDrafts tokens and how sure the drafter is of
    /// each) to the host; with q, also its distributions.
    void read(int32_t* drafts, float* probs, int slot = 0, DraftQ* q = nullptr);
    const int32_t* drafts() const;
    const float* probs() const;
    /// Of the last draft (after read), for tests (device): the final-norm rows [kBlock][2048], each draft row's 16
    /// candidates (logits and tokens, [kDrafts][16]) and its selector projection ([kDrafts][256]).
    const float* final_rows() const;
    const float* candidate_logits() const;
    const int32_t* candidate_tokens() const;
    const float* selector_rows() const;
    /// A session's K/V ring allocated (zeroed) or freed (its VRAM given back); a closed session cannot draft. Sessions
    /// start open.
    void open(int slot);
    void close(int slot);
    /// VRAM one session's ring takes.
    uint64_t session_bytes() const;
    /// Bytes of weights one draft reads (every matrix once, whatever its sessions).
    uint64_t draft_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
