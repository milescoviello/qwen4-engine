// gguf.hpp - a read-only GGUF v3 file: metadata, tensor table and the mmap'd data region.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace q4 {

enum class TensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ4_NL = 20,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    BF16 = 30,
};

/// Elements and bytes of one block of `t` (0 and 0 for a type this engine does not read).
struct BlockGeom {
    int64_t elems;
    int64_t bytes;
};
BlockGeom block_geom(TensorType t);
const char* type_name(TensorType t);

struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;  // GGUF order: shape[0] is the contiguous (input) dimension
    TensorType type;
    uint64_t offset;  // from the start of the data region
    uint64_t bytes;
    int64_t elems() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

using MetaValue = std::variant<int64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>,
                               std::vector<std::string>, std::vector<bool>>;

class GgufFile {
public:
    explicit GgufFile(const std::string& path);  // throws std::runtime_error
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& need(const std::string& name) const;  // throws if missing
    const uint8_t* data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }

    bool has(const std::string& key) const { return meta_.count(key) != 0; }
    int64_t get_int(const std::string& key) const;
    double get_float(const std::string& key) const;
    std::string get_string(const std::string& key) const;
    std::vector<int64_t> get_ints(const std::string& key) const;  // an int or bool array
    const std::map<std::string, MetaValue>& meta() const { return meta_; }
    uint64_t file_bytes() const { return size_; }
    /// Starts reading the pages under [p, p + n) of the mapping in the background.
    void will_need(const void* p, size_t n) const;
    /// Reads the file under [p, p + n) of the mapping into the page cache unless all of it is there already (large
    /// sequential reads; blocks until done).
    void cache(const void* p, size_t n) const;
    /// No read-around when t's pages fault in (for tables read a row at a time).
    void random_access(const TensorInfo& t) const;
    /// Drops t's pages from the mapping and the page cache (once its bytes live elsewhere).
    void release(const TensorInfo& t) const;

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0;
    std::map<std::string, MetaValue> meta_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> index_;
};

}  // namespace q4
