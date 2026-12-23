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

// a token's latent for the CPU's int8 dot products: per 32 values one scale (max / 127); each pair of 32-blocks' even
// and odd values (the order of the codes' low and high nibbles), the pair's scales 4 lanes a block, and 12 times the
// lanes' code sums (the weights go in as twice their E2M1 value plus 12, unsigned)
struct QLat {
    alignas(32) int8_t e[geo::LAT / 64][32], o[geo::LAT / 64][32];
    alignas(32) float s[geo::LAT / 64][8];
    alignas(32) int32_t corr[geo::LAT / 64][8];
};

void group_down_host(uint8_t* down);
void group_down_part(const uint8_t* rows, uint8_t* down, int g0, int g1);

// an expert's tokens of a step together: its weights read once for all of them
struct CpuJob {
    static constexpr int MAX = 4;
    const uint8_t *w1_codes, *w1_scales, *grouped_down;
    int n = 0;
    const float* lat[MAX];
    float* y[MAX];
};

class CpuExperts {
public:
    explicit CpuExperts(int threads);
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    void run(const std::vector<CpuJob>& jobs);
    uint64_t cols_read() const { return cols_read_.load(std::memory_order_relaxed); }

private:
    void work();
    void part();

    std::vector<std::thread> threads_;
    std::vector<float> h_;
    std::vector<QLat> qlat_;
    std::vector<uint32_t> mask_;
    const std::vector<CpuJob>* jobs_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> left_{0}, next_{0};
    std::atomic<uint64_t> cols_read_{0};
    std::unique_ptr<std::atomic<int>[]> up_done_;
    int done_cap_ = 0;
    std::atomic<bool> stop_{false};
};

// a store to the line ends the wait, the GPU's over the bus included
void nap_until(const volatile unsigned* w, unsigned want, uint64_t ticks);

}  // namespace m5
