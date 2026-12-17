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
    uint64_t offset;  // from the start of the data region of its file
    uint64_t bytes;
    int part = 0;  // the file it is in (see GgufFile)
    int64_t elems() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

using MetaValue = std::variant<int64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>,
                               std::vector<std::string>, std::vector<bool>>;

/// A model file, or a comma-separated list of them: each later file's tensors replace the tensors of the same name and
/// shape (their type may differ), so a small file can carry other weights over a full model. Metadata come from the
/// first.
class GgufFile {
public:
    explicit GgufFile(const std::string& path);  // throws std::runtime_error
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& need(const std::string& name) const;  // throws if missing
    const uint8_t* data(const TensorInfo& t) const {
        return parts_[t.part].base + parts_[t.part].data_start + t.offset;
    }

    bool has(const std::string& key) const { return meta_.count(key) != 0; }
    int64_t get_int(const std::string& key) const;
    double get_float(const std::string& key) const;
    std::string get_string(const std::string& key) const;
    std::vector<int64_t> get_ints(const std::string& key) const;  // an int or bool array
    const std::map<std::string, MetaValue>& meta() const { return meta_; }
    uint64_t file_bytes() const { return parts_[0].size; }
    /// The file t is in, and where its data starts there.
    const std::string& path(const TensorInfo& t) const { return parts_[t.part].path; }
    uint64_t file_offset(const TensorInfo& t) const { return parts_[t.part].data_start + t.offset; }
    /// Drops t's pages from the mapping and the page cache (once its bytes live elsewhere).
    void release(const TensorInfo& t) const;

private:
    struct Part {
        std::string path;
        int fd = -1;
        const uint8_t* base = nullptr;
        uint64_t size = 0, data_start = 0;
    };
    // maps one file and reads its header: its metadata into meta (null: dropped), its tensors
    void open_part(const std::string& path, std::map<std::string, MetaValue>* meta, std::vector<TensorInfo>& out);
    std::vector<Part> parts_;
    std::map<std::string, MetaValue> meta_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> index_;
};

}  // namespace q4
