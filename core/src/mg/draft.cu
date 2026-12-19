// draft.cu - Muse Glimmer's DFlash2 drafter: the shared core (df2core.cuh) at its geometry.
#include "df2core.cuh"
#include "mg/draft.hpp"
#include "mg/geo.hpp"

namespace mg {
namespace {

struct MuseGeo {
    static constexpr int N = geo::NE, NH = 32, NKV = 8, FF = geo::FF, B = Drafter::kBlock, MAXS = 1;
    static constexpr int TOPP = 112;  // the head's 202,048 rows in parts of 1,804
    static constexpr float EPS = 1e-5f;
    static constexpr double THETA = 5e5;
};
static_assert(geo::V % MuseGeo::TOPP == 0 && geo::V / MuseGeo::TOPP <= 2048, "the head's parts");

}  // namespace

static_assert(Drafter::kWindow == q4::df2::WIN && Drafter::kRing == q4::df2::RING, "the drafter's window and ring");

struct Drafter::Impl : q4::df2::Core<MuseGeo> {
    using Core::Core;
};

Drafter::Drafter(const std::string& path, const q4::DrafterTarget& tg) : p_(new Impl(path)) {
    p_->load(tg, 1);
}
Drafter::~Drafter() = default;

const std::vector<int>& Drafter::tap_layers() const {
    return p_->taps;
}
void Drafter::context(const float* taps, int n, int pos0, cudaStream_t st) {
    p_->context(taps, n, pos0, st, 0);
}
void Drafter::draft(int anchor, int s) {
    const int slot = 0;
    p_->draft_batch(&slot, &anchor, &s, 1, nullptr);
}
void Drafter::read(int32_t* drafts, float* probs, Q* q) {
    p_->read(drafts, probs, 0, q);
}
void Drafter::warm() {
    p_->warm();
}
uint64_t Drafter::session_bytes() const {
    return p_->session_bytes();
}
void Drafter::save_rings(void* host) const {
    p_->save_rings(0, host);
}
void Drafter::load_rings(const void* host) {
    p_->load_rings(0, host);
}
uint64_t Drafter::draft_bytes() const {
    return p_->draft_bytes();
}

}  // namespace mg
