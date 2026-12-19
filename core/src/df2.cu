// df2.cu - Qwen4's DFlash2 drafter: the shared core (df2core.cuh) at its geometry.
#include "df2.hpp"
#include "df2core.cuh"

namespace q4 {
namespace {

struct QwenGeo {
    static constexpr int N = 2048, NH = 16, NKV = 2, FF = 6144, B = Drafter::kBlock, MAXS = Drafter::kMaxSessions;
    static constexpr int TOPP = 32;  // the draft vocabulary's parts (up to 2048 tokens each)
    static constexpr float EPS = 1e-6f;
    static constexpr double THETA = 1e7;
};

}  // namespace

struct Drafter::Impl : df2::Core<QwenGeo> {
    using Core::Core;
};

Drafter::Drafter(const std::string& path, const DrafterTarget& tg, int sessions) : p_(new Impl(path)) {
    p_->load(tg, sessions);
}
Drafter::~Drafter() = default;

const std::vector<int>& Drafter::tap_layers() const {
    return p_->taps;
}
void Drafter::context(const float* taps, int n, int pos0, cudaStream_t st, int slot) {
    p_->context(taps, n, pos0, st, slot);
}
void Drafter::warm() {
    p_->warm();
}
void Drafter::draft(int anchor, int s, int slot) {
    p_->draft_batch(&slot, &anchor, &s, 1, nullptr);
}
void Drafter::draft_batch(const int* slots, const int* anchors, const int* s, int G, const DraftSampling* sampling) {
    p_->draft_batch(slots, anchors, s, G, sampling);
}
void Drafter::read(int32_t* drafts, float* probs, int slot, DraftQ* q) {
    p_->read(drafts, probs, slot, q);
}
const int32_t* Drafter::drafts() const {
    return p_->drafts;
}
const float* Drafter::probs() const {
    return p_->probs;
}
const float* Drafter::final_rows() const {
    return p_->fn;
}
const float* Drafter::candidate_logits() const {
    return p_->topv + df2::TOPK;
}
const int32_t* Drafter::candidate_tokens() const {
    return p_->topt + df2::TOPK;
}
const float* Drafter::selector_rows() const {
    return p_->hsel + df2::RANK;
}
void Drafter::open(int slot) {
    p_->open(slot);
}
void Drafter::close(int slot) {
    p_->close(slot);
}
uint64_t Drafter::session_bytes() const {
    return p_->session_bytes();
}
uint64_t Drafter::draft_bytes() const {
    return p_->draft_bytes();
}

}  // namespace q4
