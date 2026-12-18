// loader.hpp - routed experts from the checkpoint (the page cache, else the disk) to their VRAM slots: worker threads
// copy each expert's four tensors into a pinned staging ring and queue its upload on a copy stream; a batch of loads is
// waited for as one (the compute stream waits on the copy stream after the last).
#pragma once
#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace m5 {

struct ExpertLoad {
    const uint8_t* src[4];  // w1 codes, w1 scales, w2 codes, w2 scales in the checkpoint's mapping
    uint8_t* dst;           // the VRAM slot
};

class Loader {
public:
    Loader(int threads, int stage_slots);
    ~Loader();
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;

    void add(const ExpertLoad& l);
    /// returns once every load added so far is uploaded or queued for upload, and makes `st` wait for the uploads
    void wait(cudaStream_t st);

private:
    void work();

    cudaStream_t copy_ = nullptr;
    uint8_t* stage_ = nullptr;
    std::vector<cudaEvent_t> ev_;
    std::vector<bool> busy_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_, slot_cv_;
    std::deque<ExpertLoad> queue_;
    int pending_ = 0;
    bool stop_ = false;
    std::string error_;
};

}  // namespace m5
