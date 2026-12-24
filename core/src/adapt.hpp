#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "moe.cuh"

namespace q4 {

class ExpertAdapter {
public:
    void watch(std::vector<MoeWeights*> layers) { layers_ = std::move(layers); }
    /// The VRAM must be idle until take_back.
    void lend(void* vram, uint64_t bytes);
    void take_back(cudaStream_t st);
    /// Between steps only.
    int adapt(const std::vector<uint64_t>& routed_so_far, int max_swaps, cudaStream_t st);

private:
    struct Loan {
        uint8_t* vram;
        int layer = -1, expert = -1;
    };
    void score(const std::vector<uint64_t>& routed_so_far);
    double score_of(int layer, int expert) const { return score_[(size_t)layer * kExperts + expert]; }
    double held(const Loan& x) const { return x.layer < 0 ? 0.0 : score_of(x.layer, x.expert); }
    int swap(int max_swaps, std::vector<char>& moved, cudaStream_t st);
    void loan(int max_copies, std::vector<char>& moved, cudaStream_t st);
    void commit(const std::vector<char>& moved, cudaStream_t st);

    std::vector<MoeWeights*> layers_;
    std::vector<Loan> loans_;
    std::vector<uint64_t> last_;
    std::vector<double> score_;
};

}  // namespace q4
