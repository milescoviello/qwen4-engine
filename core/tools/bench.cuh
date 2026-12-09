// Kernel-only timing for the test tools: a CUDA graph of reps x (L2 flush, work) minus a graph of reps x flush, so
// each run starts with the weights out of L2 and host launch gaps do not count.
#pragma once
#include <cuda_runtime.h>

#include <functional>
#include <stdexcept>

namespace q4bench {

__global__ void k_flush(const uint4* p, size_t n, unsigned* sink) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldcg(p + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9E3779B9u) *sink = a;
}

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

/// Microseconds per run of `work` (which enqueues on the given stream), weights cold in L2.
inline double kernel_us(const std::function<void(cudaStream_t)>& work, int reps = 20) {
    static void* buf = nullptr;
    constexpr size_t kBytes = 256ull << 20;
    if (buf == nullptr) {
        ck(cudaMalloc(&buf, kBytes));
        ck(cudaMemset(buf, 1, kBytes));
    }
    cudaStream_t st;
    ck(cudaStreamCreate(&st));
    auto timed = [&](bool with_work) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < reps; ++i) {
            k_flush<<<656, 256, 0, st>>>(static_cast<const uint4*>(buf), kBytes / 16, static_cast<unsigned*>(buf));
            if (with_work) work(st);
        }
        ck(cudaStreamEndCapture(st, &g));
        ck(cudaGraphInstantiate(&ge, g, 0));
        ck(cudaGraphLaunch(ge, st));
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0, st);
        ck(cudaGraphLaunch(ge, st));
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1));
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        return ms * 1000.0 / reps;
    };
    const double both = timed(true), flush = timed(false);
    cudaStreamDestroy(st);
    return both - flush;
}

}  // namespace q4bench
