#include "loader.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>
#include <string>

#include "geo.hpp"

namespace m5 {

using namespace geo;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

const uint64_t kPart[4] = {W1B, S1B, W2B, S2B};

// ask the kernel to start reading a mapped range (it is page-aligned outward)
void will_need(const uint8_t* p, uint64_t n) {
    static const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    uintptr_t a = uintptr_t(p) & ~(page - 1), b = (uintptr_t(p) + n + page - 1) & ~(page - 1);
    madvise(reinterpret_cast<void*>(a), b - a, MADV_WILLNEED);
}

}  // namespace

Loader::Loader(int threads, int stage_slots) : ev_(stage_slots), busy_(stage_slots, false) {
    ck(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "copy stream");
    ck(cudaMallocHost(&stage_, uint64_t(stage_slots) * SLOT), "pinned staging");
    for (auto& e : ev_) {
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(e, copy_), "event");
    }
    for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { work(); });
}

Loader::~Loader() {
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    slot_cv_.notify_all();
    for (auto& t : threads_) t.join();
    cudaStreamSynchronize(copy_);
    for (auto e : ev_) cudaEventDestroy(e);
    cudaFreeHost(stage_);
    cudaStreamDestroy(copy_);
}

void Loader::add(const ExpertLoad& l) {
    for (int i = 0; i < 4; ++i) will_need(l.src[i], kPart[i]);
    {
        std::lock_guard<std::mutex> g(mu_);
        queue_.push_back(l);
        ++pending_;
    }
    cv_.notify_one();
}

void Loader::work() {
    for (;;) {
        ExpertLoad l;
        int s = -1;
        {
            std::unique_lock<std::mutex> g(mu_);
            cv_.wait(g, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            l = queue_.front();
            queue_.pop_front();
            slot_cv_.wait(g, [&] {
                for (size_t i = 0; i < busy_.size(); ++i)
                    if (!busy_[i]) return s = int(i), true;
                return stop_;
            });
            if (stop_) return;
            busy_[s] = true;
        }
        std::string err;
        try {
            ck(cudaEventSynchronize(ev_[s]), "staging");
            uint8_t* dst = stage_ + uint64_t(s) * SLOT;
            for (int i = 0; i < 4; ++i) std::memcpy(dst, l.src[i], kPart[i]), dst += kPart[i];
            ck(cudaMemcpyAsync(l.dst, stage_ + uint64_t(s) * SLOT, SLOT, cudaMemcpyHostToDevice, copy_), "upload");
            ck(cudaEventRecord(ev_[s], copy_), "event");
        } catch (const std::exception& x) {
            err = x.what();
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            busy_[s] = false;
            if (!err.empty() && error_.empty()) error_ = err;
            --pending_;
        }
        slot_cv_.notify_one();
        done_cv_.notify_all();
    }
}

void Loader::wait(cudaStream_t st) {
    std::unique_lock<std::mutex> g(mu_);
    done_cv_.wait(g, [&] { return pending_ == 0; });
    if (!error_.empty()) throw std::runtime_error("expert loads: " + error_);
    g.unlock();
    cudaEvent_t e;
    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    ck(cudaEventRecord(e, copy_), "event");
    ck(cudaStreamWaitEvent(st, e, 0), "wait");
    cudaEventDestroy(e);
}

}  // namespace m5
