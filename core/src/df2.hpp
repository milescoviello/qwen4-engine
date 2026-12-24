#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace q4 {

struct DrafterTarget {
    const uint8_t* embd = nullptr;
    int embd_type = 0;
    uint64_t embd_row_bytes = 0;
    const GgufFile* gguf = nullptr;
    std::string vocab_file;
    bool host_codebooks = false;
    const uint8_t* head_q8 = nullptr;
    int head_rows = 0;
};

struct DraftSampling {
    float temperature = 0.0f, top_p = 1.0f;
    int top_k = 16;
    uint32_t seed = 0;
};
template <int ND>
struct DraftQT {
    float of[ND];
    int32_t tok[ND][16];
    float q[ND][16];
    int32_t best[ND];
    float best_p[ND];
};
using DraftQ = DraftQT<7>;

class Drafter {
public:
    static constexpr int kBlock = 8, kDrafts = kBlock - 1, kMaxRows = 16, kMaxSessions = 4;
    static constexpr int kWindow = 2048;
    static_assert(kDrafts == 7, "DraftQ holds 7 drafts");
    Drafter(const std::string& pack, const DrafterTarget& target, int sessions = 1);
    ~Drafter();
    const std::vector<int>& tap_layers() const;
    void context(const float* taps, int n, int pos0, cudaStream_t st, int slot = 0);
    void warm();
    void draft(int anchor, int s, int slot = 0);
    void draft_batch(const int* slots, const int* anchors, const int* s, int G,
                     const DraftSampling* sampling = nullptr);
    void read(int32_t* drafts, float* probs, int slot = 0, DraftQ* q = nullptr);
    const int32_t* drafts() const;
    const float* probs() const;
    const float* final_rows() const;
    const float* candidate_logits() const;
    const int32_t* candidate_tokens() const;
    const float* selector_rows() const;
    void open(int slot);
    void close(int slot);
    uint64_t session_bytes() const;
    uint64_t draft_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
