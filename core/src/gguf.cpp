// gguf.cpp - see gguf.hpp.
#include "gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace q4 {

BlockGeom block_geom(TensorType t) {
    switch (t) {
        case TensorType::F32:
            return {1, 4};
        case TensorType::F16:
            return {1, 2};
        case TensorType::BF16:
            return {1, 2};
        case TensorType::I32:
            return {1, 4};
        case TensorType::Q4_0:
            return {32, 18};
        case TensorType::Q5_0:
            return {32, 22};
        case TensorType::Q8_0:
            return {32, 34};
        case TensorType::IQ4_NL:
            return {32, 18};
        case TensorType::Q4_K:
            return {256, 144};
        case TensorType::Q5_K:
            return {256, 176};
        case TensorType::Q6_K:
            return {256, 210};
        case TensorType::IQ4_XS:
            return {256, 136};
        default:
            return {0, 0};
    }
}

const char* type_name(TensorType t) {
    switch (t) {
        case TensorType::F32:
            return "F32";
        case TensorType::F16:
            return "F16";
        case TensorType::BF16:
            return "BF16";
        case TensorType::I32:
            return "I32";
        case TensorType::Q4_0:
            return "Q4_0";
        case TensorType::Q5_0:
            return "Q5_0";
        case TensorType::Q8_0:
            return "Q8_0";
        case TensorType::IQ4_NL:
            return "IQ4_NL";
        case TensorType::Q4_K:
            return "Q4_K";
        case TensorType::Q5_K:
            return "Q5_K";
        case TensorType::Q6_K:
            return "Q6_K";
        case TensorType::IQ4_XS:
            return "IQ4_XS";
        default:
            return "?";
    }
}

namespace {

enum : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 };

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    template <class T>
    T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
    double num(uint32_t t, bool& is_int, int64_t& iv) {
        is_int = true;
        switch (t) {
            case U8:
                iv = get<uint8_t>();
                return (double)iv;
            case I8:
                iv = get<int8_t>();
                return (double)iv;
            case U16:
                iv = get<uint16_t>();
                return (double)iv;
            case I16:
                iv = get<int16_t>();
                return (double)iv;
            case U32:
                iv = get<uint32_t>();
                return (double)iv;
            case I32:
                iv = get<int32_t>();
                return (double)iv;
            case U64:
                iv = (int64_t)get<uint64_t>();
                return (double)iv;
            case I64:
                iv = get<int64_t>();
                return (double)iv;
            case BOOL:
                iv = get<uint8_t>() != 0;
                return (double)iv;
            case F32:
                is_int = false;
                return get<float>();
            case F64:
                is_int = false;
                return get<double>();
            default:
                throw std::runtime_error("gguf: bad scalar type");
        }
    }
};

}  // namespace

GgufFile::GgufFile(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0) throw std::runtime_error("gguf: cannot stat " + path);
    size_ = (uint64_t)st.st_size;
    void* m = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("gguf: cannot mmap " + path);
    base_ = static_cast<const uint8_t*>(m);

    Reader r{base_, base_ + size_};
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);  // "GGUF"
    const uint32_t version = r.get<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("gguf: unsupported version");
    const uint64_t n_tensors = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == STR) {
            meta_[key] = r.str();
        } else if (t == ARR) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (et == STR) {
                std::vector<std::string> v(n);
                for (auto& s : v) s = r.str();
                meta_[key] = std::move(v);
            } else {
                std::vector<int64_t> iv;
                std::vector<double> fv;
                bool any_float = false;
                for (uint64_t j = 0; j < n; ++j) {
                    bool is_int;
                    int64_t x = 0;
                    const double d = r.num(et, is_int, x);
                    if (!is_int) any_float = true;
                    iv.push_back(x);
                    fv.push_back(d);
                }
                if (any_float)
                    meta_[key] = std::move(fv);
                else
                    meta_[key] = std::move(iv);
            }
        } else {
            bool is_int;
            int64_t x = 0;
            const double d = r.num(t, is_int, x);
            if (t == BOOL)
                meta_[key] = x != 0;
            else if (is_int)
                meta_[key] = x;
            else
                meta_[key] = d;
        }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        for (uint32_t d = 0; d < nd; ++d) ti.shape.push_back((int64_t)r.get<uint64_t>());
        ti.type = (TensorType)r.get<uint32_t>();
        ti.offset = r.get<uint64_t>();
        const BlockGeom g = block_geom(ti.type);
        ti.bytes = g.elems ? (uint64_t)(ti.elems() / g.elems * g.bytes) : 0;
        index_[ti.name] = tensors_.size();
        tensors_.push_back(std::move(ti));
    }
    uint64_t align = 32;
    if (has("general.alignment")) align = (uint64_t)get_int("general.alignment");
    const uint64_t pos = (uint64_t)(r.p - base_);
    data_start_ = (pos + align - 1) / align * align;
    for (const auto& t : tensors_)
        if (data_start_ + t.offset + t.bytes > size_)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past the file");
}

namespace {

// the whole pages under [p, p + n)
std::pair<uintptr_t, size_t> pages(const void* p, size_t n) {
    static const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t)p & ~(pg - 1), b = ((uintptr_t)p + n + pg - 1) & ~(pg - 1);
    return {a, b - a};
}

}  // namespace

void GgufFile::will_need(const void* p, size_t n) const {
    const auto [a, len] = pages(p, n);
    madvise(reinterpret_cast<void*>(a), len, MADV_WILLNEED);
}

void GgufFile::cache(const void* p, size_t n) const {
    const auto [a, len] = pages(p, n);
    std::vector<unsigned char> in((len + 4095) / 4096);
    if (mincore(reinterpret_cast<void*>(a), len, in.data()) == 0 &&
        std::all_of(in.begin(), in.end(), [](unsigned char c) { return (c & 1) != 0; }))
        return;
    std::vector<uint8_t> buf(4u << 20);
    for (size_t o = 0; o < len; o += buf.size())
        if (pread(fd_, buf.data(), std::min(buf.size(), len - o), (off_t)(a - (uintptr_t)base_ + o)) < 0) return;
}

void GgufFile::random_access(const TensorInfo& t) const {
    const auto [a, len] = pages(data(t), t.bytes);
    madvise(reinterpret_cast<void*>(a), len, MADV_RANDOM);
}

void GgufFile::release(const TensorInfo& t) const {
    const auto [a, len] = pages(data(t), t.bytes);
    madvise(reinterpret_cast<void*>(a), len, MADV_DONTNEED);
    posix_fadvise(fd_, (off_t)(a - (uintptr_t)base_), (off_t)len, POSIX_FADV_DONTNEED);
}

GgufFile::~GgufFile() {
    if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
}

const TensorInfo* GgufFile::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& GgufFile::need(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (t == nullptr) throw std::runtime_error("gguf: missing tensor " + name);
    return *t;
}

int64_t GgufFile::get_int(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) throw std::runtime_error("gguf: missing key " + key);
    if (auto* v = std::get_if<int64_t>(&it->second)) return *v;
    if (auto* b = std::get_if<bool>(&it->second)) return *b ? 1 : 0;
    throw std::runtime_error("gguf: key " + key + " is not an integer");
}

double GgufFile::get_float(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) throw std::runtime_error("gguf: missing key " + key);
    if (auto* v = std::get_if<double>(&it->second)) return *v;
    if (auto* i = std::get_if<int64_t>(&it->second)) return (double)*i;
    throw std::runtime_error("gguf: key " + key + " is not a number");
}

std::string GgufFile::get_string(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) throw std::runtime_error("gguf: missing key " + key);
    if (auto* s = std::get_if<std::string>(&it->second)) return *s;
    throw std::runtime_error("gguf: key " + key + " is not a string");
}

std::vector<int64_t> GgufFile::get_ints(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) throw std::runtime_error("gguf: missing key " + key);
    if (auto* v = std::get_if<std::vector<int64_t>>(&it->second)) return *v;
    throw std::runtime_error("gguf: key " + key + " is not an integer array");
}

}  // namespace q4
