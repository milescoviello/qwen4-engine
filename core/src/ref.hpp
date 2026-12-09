// ref.hpp - the reference decode path: every op as a plain CUDA kernel, one token at a time, fp32 activations and
// state. It is the correctness baseline the fast kernels are checked against (and is checked itself against the
// llama.cpp oracle dumps).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

struct RefOptions {
    std::string gguf;
    int max_ctx = 8192;
    /// Mimic the oracle's rounding: activations of quantized-weight matmuls as int8 per 32 with an fp16 scale, K/V
    /// cached as fp16. Only for checking the math against the oracle; the real path keeps fp32.
    bool emulate_oracle = false;
};

/// Called after named points of the forward pass with a device pointer to `n` floats (e.g. "l_last-12").
using DumpFn = std::function<void(const std::string& name, const float* dev, int64_t n)>;

class RefModel {
public:
    explicit RefModel(const RefOptions& o);
    ~RefModel();
    /// Runs one token at position `pos` (positions must arrive in order from 0). Writes n_vocab logits to host
    /// `logits`.
    void forward(int32_t token, int pos, float* logits, const DumpFn& dump = nullptr);
    int n_vocab() const;
    /// Top-8 expert ids of each layer for the last token (40 x 8).
    const std::vector<int32_t>& last_routing() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4
