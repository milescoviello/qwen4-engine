// st.hpp - a checkpoint of safetensors shards (consolidated.safetensors.index.json), mmap'd read-only.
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
    int fd;        // its shard, open for pread
    int dfd;       // the same shard open with O_DIRECT
    uint64_t off;  // where it starts in that file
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

    /// The tensor `name`, checked against `dtype` and `shape`; throws if missing or different.
    const Tensor& get(const std::string& name, DType dtype, const std::vector<int64_t>& shape) const;
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    /// every tensor of the safetensors file at `path` in place of the checkpoint's of the same name, type and shape (a
    /// tensor the checkpoint lacks, or of another type or shape, is an error); returns how many
    int override_with(const std::string& path);
    const std::string& dir() const { return dir_; }
    /// the mapped files' pages out of the process and the page cache, but for `keep`'s: after loading, the rest is
    /// read again only from tensors that ask for it (an image's encoder)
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
    // the file mapped (kept until the checkpoint goes), and each of its tensors given to `add`
    void map_file(const std::string& path, const std::function<void(const std::string&, const Tensor&)>& add);
};

std::string read_file(const std::string& path);

}  // namespace m5
