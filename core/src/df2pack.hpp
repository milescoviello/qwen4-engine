// df2pack.hpp - a read-only DFlash2 drafter pack (DF2P v1): "DF2P", version, index length, a text index of
// "cfg KEY VALUE" and "t NAME DTYPE ROWS COLS OFFSET BYTES" lines, then the tensor data.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace q4 {

struct Df2Tensor {
    std::string name, dtype;  // dtype: q8_0 (GGUF blocks of 34 bytes), iq4_nl (of 18), f32 or bf16
    int64_t rows = 0, cols = 0;
    uint64_t offset = 0, bytes = 0;
};

class Df2Pack {
public:
    explicit Df2Pack(const std::string& path);  // throws std::runtime_error
    ~Df2Pack();
    Df2Pack(const Df2Pack&) = delete;
    Df2Pack& operator=(const Df2Pack&) = delete;

    const std::vector<Df2Tensor>& tensors() const { return tensors_; }
    const Df2Tensor& need(const std::string& name) const;  // throws if missing
    const uint8_t* data(const Df2Tensor& t) const { return base_ + data_start_ + t.offset; }
    int cfg_int(const std::string& key) const;
    double cfg_float(const std::string& key) const;
    std::vector<int> cfg_ints(const std::string& key) const;  // a comma-separated list

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0;
    std::map<std::string, std::string> cfg_;
    std::vector<Df2Tensor> tensors_;
    std::map<std::string, size_t> index_;
};

}  // namespace q4
