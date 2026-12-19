// cpuexp.hpp - routed experts on the CPU (AVX2 and AVX-VNNI) from the checkpoint's mapping, for the experts a decoding
// step routes to that are not in VRAM: the GPU goes on with the mixer meanwhile, and nothing crosses the bus but the
// results.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "geo.hpp"

namespace m5 {

/// a token's latent for the CPU's int8 dot products: per 32 values one scale (max / 127); each pair of 32-blocks' even
/// and odd values (the order of the codes' low and high nibbles), the pair's scales 4 lanes a block, and 12 times the
/// lanes' code sums (the weights go in as twice their E2M1 value plus 12, unsigned)
struct QLat {
    alignas(32) int8_t e[geo::LAT / 64][32], o[geo::LAT / 64][32];
    alignas(32) float s[geo::LAT / 64][8];
    alignas(32) int32_t corr[geo::LAT / 64][8];
};

/// a RAM copy's down projection (w2 codes | scales, geo::DOWNB bytes) into the grouped order, in place
void group_down_host(uint8_t* down);
/// groups [g0, g1) of a down projection in row order (rows: w2 codes | scales) written in the grouped order into down
void group_down_part(const uint8_t* rows, uint8_t* down, int g0, int g1);

/// one expert for up to MAX tokens (its weights read once for all of them)
struct CpuJob {
    static constexpr int MAX = 4;
    const uint8_t* src[3];  // w1 codes, w1 scales, the grouped down projection
    int n = 0;              // tokens
    const float* lat[MAX];  // each token's latent, 768
    float* y[MAX];          // W2 . sqrelu(W1 . lat), 768
};

class CpuExperts {
public:
    explicit CpuExperts(int threads);
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    /// computes every job, the rows split over the threads; returns when all are done
    void run(const std::vector<CpuJob>& jobs);
    /// hidden columns read by the down projections so far (nonzero for a token of their job)
    uint64_t cols_read() const { return cols_read_.load(std::memory_order_relaxed); }

private:
    void work();
    void part();

    std::vector<std::thread> threads_;
    std::vector<float> h_;
    std::vector<QLat> qlat_;      // each job's tokens' latents, CpuJob::MAX apart
    std::vector<uint32_t> mask_;  // each job's hidden columns nonzero for one of its tokens: a bit each, a word a group
    const std::vector<CpuJob>* jobs_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> left_{0}, next_{0};
    std::atomic<uint64_t> cols_read_{0};
    std::unique_ptr<std::atomic<int>[]> up_done_;  // each job's up-row chunks done
    int done_cap_ = 0;
    std::atomic<bool> stop_{false};
};

}  // namespace m5
