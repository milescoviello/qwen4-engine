// draft.hpp - Muse Glimmer's DFlash2 drafter (Meta's assistant release, packed by train/df2_pack.py): the shared core
// (df2core.cuh) at its geometry. It reads the residual after the model's blocks 1, 13, 25, 37 and 49 of every position
// the session reads (context) and proposes the 15 tokens after the newest one in one pass over a block of 16 (draft),
// scored by the model's own Q8_0 head; the model checks every draft, so drafts change only the speed.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "df2.hpp"

namespace mg {

class Drafter {
public:
    static constexpr int kBlock = 16, kDrafts = kBlock - 1, kMaxRows = 16;
    static constexpr int kWindow = 2048,
                         kRing = 4096;  // the context positions a draft reads; the positions a ring keeps
    using Q = q4::DraftQT<kDrafts>;
    /// the pack's weights and one session's rings; the target lends its embedding rows and its head
    Drafter(const std::string& pack, const q4::DrafterTarget& target);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;
    /// the blocks whose output rows a tap row holds, in tap order
    const std::vector<int>& tap_layers() const;
    /// rows [0, n) of taps ([row][tap][NE] floats, device) at positions pos0.. into the rings; n <= 16. After the work
    /// queued on st so far; st's later work waits for it
    void context(const float* taps, int n, int pos0, cudaStream_t st);
    /// the block after `anchor` (the newest token, at position s): read() then gives its drafts
    void draft(int anchor, int s);
    /// the last draft's tokens and how sure the drafter is of each (kDrafts each); with q, its distributions
    void read(int32_t* drafts, float* probs, Q* q = nullptr);
    /// every graph built now, before a timed run
    void warm();
    uint64_t session_bytes() const;
    /// the session's context rings to host memory (session_bytes()) and back: a parked conversation keeps the context
    /// its drafts read (the rings hold the newest positions read, RING of them)
    void save_rings(void* host) const;
    void load_rings(const void* host);
    uint64_t draft_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace mg
