// df2pack.cpp - see df2pack.hpp.
#include "df2pack.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <sstream>
#include <stdexcept>

namespace q4 {

Df2Pack::Df2Pack(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("df2pack: cannot open " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0) throw std::runtime_error("df2pack: cannot stat " + path);
    size_ = (uint64_t)st.st_size;
    void* m = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("df2pack: cannot mmap " + path);
    base_ = static_cast<const uint8_t*>(m);
    uint32_t hdr[3];
    if (size_ < sizeof(hdr)) throw std::runtime_error("df2pack: " + path + " is too short");
    std::memcpy(hdr, base_, sizeof(hdr));
    if (std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) throw std::runtime_error("df2pack: not a DF2P v1 pack");
    data_start_ = sizeof(hdr) + hdr[2];
    if (data_start_ > size_) throw std::runtime_error("df2pack: the index runs past the file");
    std::istringstream index(std::string(reinterpret_cast<const char*>(base_ + sizeof(hdr)), hdr[2]));
    for (std::string line; std::getline(index, line);) {
        std::istringstream ls(line);
        std::string kind;
        ls >> kind;
        if (kind == "cfg") {
            std::string key, value;
            ls >> key >> value;
            cfg_[key] = value;
        } else if (kind == "t") {
            Df2Tensor t;
            ls >> t.name >> t.dtype >> t.rows >> t.cols >> t.offset >> t.bytes;
            if (!ls || t.rows < 1 || t.cols < 1 || data_start_ + t.offset + t.bytes > size_)
                throw std::runtime_error("df2pack: bad tensor line: " + line);
            const uint64_t n = (uint64_t)t.rows * t.cols;
            const bool blocks = t.dtype == "q8_0" || t.dtype == "iq4_nl";
            const uint64_t want = t.dtype == "q8_0"     ? n / 32 * 34
                                  : t.dtype == "iq4_nl" ? n / 32 * 18
                                  : t.dtype == "f32"    ? n * 4
                                  : t.dtype == "bf16"   ? n * 2
                                                        : 0;
            if (want == 0 || want != t.bytes || (blocks && t.cols % 32 != 0))
                throw std::runtime_error("df2pack: unexpected type or size for " + t.name);
            index_[t.name] = tensors_.size();
            tensors_.push_back(t);
        }
    }
}

Df2Pack::~Df2Pack() {
    if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
}

const Df2Tensor& Df2Pack::need(const std::string& name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) throw std::runtime_error("df2pack: no tensor " + name);
    return tensors_[it->second];
}

int Df2Pack::cfg_int(const std::string& key) const {
    const auto it = cfg_.find(key);
    if (it == cfg_.end()) throw std::runtime_error("df2pack: no cfg " + key);
    return std::stoi(it->second);
}

double Df2Pack::cfg_float(const std::string& key) const {
    const auto it = cfg_.find(key);
    if (it == cfg_.end()) throw std::runtime_error("df2pack: no cfg " + key);
    return std::stod(it->second);
}

std::vector<int> Df2Pack::cfg_ints(const std::string& key) const {
    const auto it = cfg_.find(key);
    if (it == cfg_.end()) throw std::runtime_error("df2pack: no cfg " + key);
    std::vector<int> v;
    std::istringstream ss(it->second);
    for (std::string x; std::getline(ss, x, ',');) v.push_back(std::stoi(x));
    return v;
}

}  // namespace q4
