#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace m5 {

enum class DType { BF16, F32, U8 };

struct Tensor {
    DType dtype;
    std::vector<int64_t> shape;
    const uint8_t* data;
    uint64_t bytes;
    int fd;
    int dfd;
    uint64_t off;
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class Checkpoint {
public:
    explicit Checkpoint(const std::string& dir);
    ~Checkpoint();
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    const Tensor& get(const std::string& name, DType dtype, const std::vector<int64_t>& shape) const;
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    int override_with(const std::string& path);
    const std::string& dir() const { return dir_; }
    void release_except(const Tensor& keep) const;

private:
    struct Map {
        void* base;
        uint64_t size;
        int fd, dfd;
    };
    std::string dir_;
    std::vector<Map> maps_;
    std::map<std::string, Tensor> tensors_;
    void map_file(const std::string& path, const std::function<void(const std::string&, const Tensor&)>& add);
};

std::string read_file(const std::string& path);

}  // namespace m5
