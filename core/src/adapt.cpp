#include "adapt.hpp"

#include <algorithm>
#include <utility>

namespace q4 {
namespace {

// halves a score in about seven calls
constexpr double kDecay = 0.9;

// about three standard deviations of a Poisson count, and a fifth more: a call sees about one use of a typical expert,
// so smaller margins traded experts back and forth at every call
bool beats(double out, double in) {
    return out > 1.2 * in + 1.0 && (out - in) * (out - in) > 9.0 * (out + in);
}

}  // namespace

void ExpertAdapter::lend(void* vram, uint64_t bytes) {
    const uint64_t one = moe_expert_bytes(layers_.at(0)->nl);
    for (uint64_t at = 0; at + one <= bytes; at += one) loans_.push_back({static_cast<uint8_t*>(vram) + at});
}

void ExpertAdapter::commit(const std::vector<char>& moved, cudaStream_t st) {
    for (size_t l = 0; l < layers_.size(); ++l)
        if (moved[l]) moe_commit(*layers_[l], st);
}

void ExpertAdapter::take_back(cudaStream_t st) {
    std::vector<char> moved(layers_.size(), 0);
    for (Loan& x : loans_) {
        if (x.layer < 0) continue;
        moe_unloan(*layers_[x.layer], x.expert);
        moved[x.layer] = 1;
        x.layer = x.expert = -1;
    }
    commit(moved, st);
}

void ExpertAdapter::score(const std::vector<uint64_t>& routed_so_far) {
    if (score_.empty()) score_.assign(routed_so_far.size(), 0.0), last_.assign(routed_so_far.size(), 0);
    for (size_t i = 0; i < routed_so_far.size(); ++i) {
        score_[i] = score_[i] * kDecay + (double)(routed_so_far[i] - last_[i]);
        last_[i] = routed_so_far[i];
    }
}

int ExpertAdapter::swap(int max_swaps, std::vector<char>& moved, cudaStream_t st) {
    struct Swap {
        double gain;
        int layer, out, in;
    };
    std::vector<Swap> swaps;
    for (int l = 0; l < (int)layers_.size(); ++l) {
        const MoeWeights& w = *layers_[l];
        if (w.home == nullptr) continue;
        std::vector<int> vram, host;
        for (int e = 0; e < kExperts; ++e) (moe_in_vram(w, e) ? vram : host).push_back(e);
        std::sort(vram.begin(), vram.end(), [&](int x, int y) { return score_of(l, x) < score_of(l, y); });
        std::sort(host.begin(), host.end(), [&](int x, int y) { return score_of(l, x) > score_of(l, y); });
        for (size_t k = 0; k < std::min(vram.size(), host.size()); ++k) {
            const double out = score_of(l, vram[k]), in = score_of(l, host[k]);
            if (!beats(in, out)) break;
            swaps.push_back({in - out, l, vram[k], host[k]});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& x, const Swap& y) { return x.gain > y.gain; });
    if ((int)swaps.size() > max_swaps) swaps.resize(max_swaps);
    for (const Swap& x : swaps) {
        for (Loan& y : loans_)
            if (y.layer == x.layer && y.expert == x.in) {
                moe_unloan(*layers_[x.layer], x.in);
                y.layer = y.expert = -1;
            }
        moe_swap(*layers_[x.layer], x.out, x.in, st);
        moved[x.layer] = 1;
    }
    return (int)swaps.size();
}

void ExpertAdapter::loan(int max_copies, std::vector<char>& moved, cudaStream_t st) {
    struct Host {
        double score;
        int layer, expert;
    };
    std::vector<Host> wanted;
    for (int l = 0; l < (int)layers_.size(); ++l)
        for (int e = 0; e < kExperts && layers_[l]->home != nullptr; ++e)
            if (!moe_in_vram(*layers_[l], e) && !moe_loaned(*layers_[l], e)) wanted.push_back({score_of(l, e), l, e});
    std::sort(wanted.begin(), wanted.end(), [](const Host& x, const Host& y) { return x.score > y.score; });
    std::sort(loans_.begin(), loans_.end(), [&](const Loan& x, const Loan& y) {
        return std::pair(x.layer >= 0, held(x)) < std::pair(y.layer >= 0, held(y));
    });
    const size_t most = std::min({loans_.size(), wanted.size(), (size_t)max_copies});
    for (size_t k = 0; k < most && beats(wanted[k].score, held(loans_[k])); ++k) {
        Loan& x = loans_[k];
        if (x.layer >= 0) {
            moe_unloan(*layers_[x.layer], x.expert);
            moved[x.layer] = 1;
        }
        x.layer = wanted[k].layer, x.expert = wanted[k].expert;
        moe_loan(*layers_[x.layer], x.expert, x.vram, st);
        moved[x.layer] = 1;
    }
}

int ExpertAdapter::adapt(const std::vector<uint64_t>& routed_so_far, int max_swaps, cudaStream_t st) {
    score(routed_so_far);
    std::vector<char> moved(layers_.size(), 0);
    const int swaps = swap(max_swaps, moved, st);
    loan(max_swaps, moved, st);
    commit(moved, st);
    return swaps;
}

}  // namespace q4
