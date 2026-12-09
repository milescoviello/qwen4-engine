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
};

class Drafter {
public:
    static constexpr int kBlock = 8, kDrafts = kBlock - 1, kMaxRows = 16, kMaxSessions = 4;
    /// The weights once; a K/V ring and a draft's outputs per session (1 to kMaxSessions).
    Drafter(const std::string& pack, const DrafterTarget& target, int sessions = 1);
    ~Drafter();
    /// The target layers whose attention input (the mixed streams) a tap row holds, in tap order.
    const std::vector<int>& tap_layers() const;
    /// Rows [0, n) of taps ([row][tap][2048] floats, device) at positions pos0.. into each layer's K/V ring of
    /// session `slot`; n <= 16. Runs after the work queued on st so far, and st's later work waits for it.
    void context(const float* taps, int n, int pos0, cudaStream_t st, int slot = 0);
    /// The block after `anchor` (the session's newest target token, at position s), after the drafter's earlier work
    /// only: kDrafts tokens and the selector's probability of each.
    void draft(int anchor, int s, int slot = 0);
    /// One draft of G sessions' blocks together (session slots[g] after anchors[g] at position s[g]), the weights read
    /// once for all of them; read() then gives each session's drafts.
    void draft_batch(const int* slots, const int* anchors, const int* s, int G);
    /// Waits for the drafter's work and copies the session's last draft (kDrafts tokens and probabilities) to the host.
    void read(int32_t* drafts, float* probs, int slot = 0);
    const int32_t* drafts() const;
    const float* probs() const;
    /// Of the last draft (after read), for tests (device): the final-norm rows [kBlock][2048], each draft row's 16
    /// candidates (logits and tokens, [kDrafts][16]) and its selector projection ([kDrafts][256]).
    const float* final_rows() const;
    const float* candidate_logits() const;
    const int32_t* candidate_tokens() const;
    const float* selector_rows() const;
    /// Bytes of weights one draft reads (every matrix once, whatever its sessions).
    uint64_t draft_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
