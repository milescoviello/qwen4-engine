// The fast decode path: every matmul on the tensor-core kernels, the rest as batched ops, over a window of up to 16
// tokens at a time.
#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace q4 {

struct EngineOptions {
    std::string gguf;
    int max_ctx = 2048;
};

class Engine {
public:
    explicit Engine(const EngineOptions& o);
    ~Engine();
    /// Runs the window tokens[0..T) at positions pos()..pos()+T-1 and writes T x n_vocab logits to host `logits`.
    void forward(const int32_t* tokens, int T, float* logits);
    /// The same without copying logits back (for timing); the logits stay on the device.
    void forward_device(const int32_t* tokens, int T);
    /// GPU time of the last step's two graphs, without the host work before and between them (waits for the step).
    float last_gpu_ms() const;
    int n_vocab() const;
    int pos() const;
    /// Back to position 0 with every state cleared.
    void reset();

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
