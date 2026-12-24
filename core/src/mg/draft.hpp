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
    static constexpr int kWindow = 2048, kRing = 4096;
    using Q = q4::DraftQT<kDrafts>;
    Drafter(const std::string& pack, const q4::DrafterTarget& target);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;
    const std::vector<int>& tap_layers() const;
    void context(const float* taps, int n, int pos0, cudaStream_t st);
    void draft(int anchor, int s);
    void read(int32_t* drafts, float* probs, Q* q = nullptr);
    void warm();
    uint64_t session_bytes() const;
    void save_rings(void* host) const;
    void load_rings(const void* host);
    uint64_t draft_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace mg
