#include "st.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "json.hpp"

namespace m5 {

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static DType dtype_of(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F32") return DType::F32;
    if (s == "U8") return DType::U8;
    throw std::runtime_error("unsupported safetensors dtype " + s);
}

static uint64_t dtype_size(DType d) {
    return d == DType::BF16 ? 2 : d == DType::F32 ? 4 : 1;
}

Checkpoint::Checkpoint(const std::string& dir) : dir_(dir) {
    std::string idx = read_file(dir + "/consolidated.safetensors.index.json");
    Json j = Json::parse(idx.data(), idx.data() + idx.size());
    std::set<std::string> files;
    for (auto& kv : j.at("weight_map").obj) files.insert(kv.second.str);
    for (const std::string& name : files)
        map_file(dir + "/" + name, [&](const std::string& n, const Tensor& t) { tensors_[n] = t; });
}

int Checkpoint::override_with(const std::string& path) {
    int n = 0;
    map_file(path, [&](const std::string& name, const Tensor& t) {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error(path + ": the checkpoint has no " + name + " to replace");
        if (it->second.dtype != t.dtype || it->second.shape != t.shape)
            throw std::runtime_error(path + ": " + name + " is not of the checkpoint's type and shape");
        it->second = t;
        ++n;
    });
    return n;
}

void Checkpoint::map_file(const std::string& path, const std::function<void(const std::string&, const Tensor&)>& add) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat sb;
    fstat(fd, &sb);
    uint64_t size = static_cast<uint64_t>(sb.st_size);
    void* base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("cannot map " + path);
    }
    int dfd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (dfd < 0) {
        munmap(base, size);
        close(fd);
        throw std::runtime_error("cannot open " + path + " for direct reads");
    }
    maps_.push_back({base, size, fd, dfd});
    const uint8_t* p = static_cast<const uint8_t*>(base);
    uint64_t hlen;
    std::memcpy(&hlen, p, 8);
    if (hlen + 8 > size) throw std::runtime_error("bad safetensors header in " + path);
    Json h = Json::parse(reinterpret_cast<const char*>(p + 8), reinterpret_cast<const char*>(p + 8 + hlen));
    const uint8_t* data = p + 8 + hlen;
    for (auto& kv : h.obj) {
        if (kv.first == "__metadata__") continue;
        Tensor t;
        t.dtype = dtype_of(kv.second.at("dtype").str);
        for (auto& d : kv.second.at("shape").arr) t.shape.push_back(d.i64());
        uint64_t a = kv.second.at("data_offsets").arr.at(0).i64(), b = kv.second.at("data_offsets").arr.at(1).i64();
        if (data + b > p + size || b - a != static_cast<uint64_t>(t.numel()) * dtype_size(t.dtype))
            throw std::runtime_error("bad extent for " + kv.first);
        t.data = data + a;
        t.bytes = b - a;
        t.fd = fd;
        t.dfd = maps_.back().dfd;
        t.off = 8 + hlen + a;
        add(kv.first, t);
    }
}

void Checkpoint::release_except(const Tensor& keep) const {
    const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
    auto drop = [&](const Map& m, uint64_t a, uint64_t b) {
        a = (a + page - 1) / page * page, b = b / page * page;
        if (a >= b) return;
        madvise(static_cast<uint8_t*>(m.base) + a, b - a, MADV_DONTNEED);
        posix_fadvise(m.fd, off_t(a), off_t(b - a), POSIX_FADV_DONTNEED);
    };
    for (const Map& m : maps_) {
        const auto* base = static_cast<const uint8_t*>(m.base);
        if (keep.data >= base && keep.data < base + m.size) {
            const uint64_t k0 = uint64_t(keep.data - base);
            drop(m, 0, k0);
            drop(m, k0 + keep.bytes, m.size);
        } else {
            drop(m, 0, m.size);
        }
    }
}

Checkpoint::~Checkpoint() {
    for (auto& m : maps_) munmap(m.base, m.size), close(m.fd), close(m.dfd);
}

const Tensor& Checkpoint::get(const std::string& name, DType dtype, const std::vector<int64_t>& shape) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("checkpoint has no " + name);
    if (it->second.dtype != dtype || it->second.shape != shape)
        throw std::runtime_error("unexpected type or shape: " + name);
    return it->second;
}

}  // namespace m5
