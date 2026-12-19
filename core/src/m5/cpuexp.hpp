// cpuexp.hpp - routed experts on the CPU (AVX2, fp32 sums) from the checkpoint's mapping, for the experts a decoding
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

namespace m5 {

/// one expert for up to MAX tokens (its weights read once for all of them)
struct CpuJob {
    static constexpr int MAX = 4;
    const uint8_t* src[4];  // w1 codes, w1 scales, w2 codes, w2 scales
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

private:
    void work();
    void part();

    std::vector<std::thread> threads_;
    std::vector<float> h_;
    const std::vector<CpuJob>* jobs_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> left_{0}, next_{0};
    std::unique_ptr<std::atomic<int>[]> up_done_;  // each job's up-row chunks done
    int done_cap_ = 0;
    std::atomic<bool> stop_{false};
};

}  // namespace m5
