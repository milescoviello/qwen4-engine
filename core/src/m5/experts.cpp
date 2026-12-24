// experts.cpp - the routed experts' blobs in the checkpoint and in the expert file (experts.hpp)
#include "experts.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "cpuexp.hpp"

namespace m5 {

namespace {

using namespace geo;

constexpr char kMagic[8] = {'M', '5', 'E', 'X', 'P', 'R', 'T', 'S'};
constexpr uint32_t kVersion = 1;
constexpr uint64_t kPg = 4096, kHead = kPg, kStride = (SLOT + kPg - 1) / kPg * kPg;

struct Head {
    char magic[8];
    uint32_t version, count;
    uint64_t slot, stride, print;
};

// the experts' places and their files' sizes: an expert file serves only the checkpoint it was written from
uint64_t fingerprint(const std::vector<std::array<Part, 4>>& ckpt) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    for (const auto& e : ckpt)
        for (const Part& p : e) {
            struct stat st{};
            if (fstat(p.fd, &st) != 0) throw std::runtime_error("expert file: cannot stat a checkpoint file");
            mix(p.off), mix(p.bytes), mix(uint64_t(st.st_size));
        }
    return h;
}

// the four tensors of each expert follow one another: one read takes the blob
void check_blobs(const std::vector<std::array<Part, 4>>& ckpt) {
    for (const auto& e : ckpt)
        if (e[1].off != e[0].off + e[0].bytes || e[2].off != e[1].off + e[1].bytes ||
            e[3].off != e[2].off + e[2].bytes || e[3].off + e[3].bytes - e[0].off != SLOT || e[0].fd != e[3].fd)
            throw std::runtime_error("expert file: an expert's tensors are not one blob in the checkpoint");
}

}  // namespace

std::vector<std::array<Part, 4>> expert_parts(const Checkpoint& c, const std::vector<Block>& blocks, bool mtp) {
    std::vector<std::array<Part, 4>> out;
    auto layer = [&](const std::string& p) {
        for (int e = 0; e < NE; ++e) {
            const std::string pre = p + "experts." + std::to_string(e);
            const Tensor* t[4] = {&c.get(pre + ".w1.weight", DType::U8, {FE, LAT / 2}),
                                  &c.get(pre + ".w1.weight_scale", DType::U8, {FE, LAT / 32}),
                                  &c.get(pre + ".w2.weight", DType::U8, {LAT, FE / 2}),
                                  &c.get(pre + ".w2.weight_scale", DType::U8, {LAT, FE / 32})};
            std::array<Part, 4> a;
            for (int i = 0; i < 4; ++i) a[i] = {t[i]->dfd, t[i]->off, t[i]->bytes};
            out.push_back(a);
        }
    };
    for (const Block& b : blocks)
        if (b.moe) layer("layers." + std::to_string(b.ck) + ".");
    if (mtp) layer("mtp_layers.0.");
    return out;
}

std::vector<std::array<Part, 4>> expert_file_parts(const std::string& path,
                                                   const std::vector<std::array<Part, 4>>& ckpt) {
    check_blobs(ckpt);
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) throw std::runtime_error("expert file " + path + ": " + std::strerror(errno));
    void* buf = nullptr;
    if (posix_memalign(&buf, kPg, kHead) != 0) throw std::runtime_error("expert file: no memory");
    const ssize_t n = pread(fd, buf, kHead, 0);
    Head h;
    std::memcpy(&h, buf, sizeof h);
    std::free(buf);
    struct stat st{};
    fstat(fd, &st);
    if (n != ssize_t(kHead) || std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kVersion)
        throw std::runtime_error("expert file " + path + ": not an expert file of this version (m5repack writes it)");
    if (h.count != ckpt.size() || h.slot != SLOT || h.stride != kStride || h.print != fingerprint(ckpt) ||
        uint64_t(st.st_size) < kHead + ckpt.size() * kStride)
        throw std::runtime_error("expert file " + path +
                                 ": written from another checkpoint or cut short (m5repack again)");
    std::vector<std::array<Part, 4>> out(ckpt.size());
    for (size_t k = 0; k < ckpt.size(); ++k)
        for (int i = 0; i < 4; ++i)
            out[k][i] = {fd, kHead + k * kStride + (ckpt[k][i].off - ckpt[k][0].off), ckpt[k][i].bytes};
    return out;
}

void write_expert_file(const std::string& path, const std::vector<std::array<Part, 4>>& ckpt, int threads) {
    check_blobs(ckpt);
    const std::string tmp = path + ".tmp";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("expert file " + tmp + ": " + std::strerror(errno));
    std::atomic<size_t> next{0}, done{0};
    std::string err;
    std::atomic<bool> failed{false};
    auto worker = [&] {
        void *in = nullptr, *out = nullptr;
        const uint64_t span = (kPg + SLOT + kPg - 1) / kPg * kPg + kPg;
        if (posix_memalign(&in, kPg, span) != 0 || posix_memalign(&out, kPg, kStride) != 0) {
            failed = true;
            return;
        }
        for (size_t k; !failed && (k = next++) < ckpt.size();) {
            const Part& p = ckpt[k][0];
            const uint64_t a = p.off / kPg * kPg, len = (p.off - a + SLOT + kPg - 1) / kPg * kPg;
            for (uint64_t got = 0; got < p.off - a + SLOT;) {
                const ssize_t r = pread(p.fd, static_cast<uint8_t*>(in) + got, len - got, off_t(a + got));
                if (r <= 0) {
                    failed = true;
                    break;
                }
                got += uint64_t(r);
            }
            if (failed) break;
            std::memset(out, 0, kStride);
            std::memcpy(out, static_cast<uint8_t*>(in) + (p.off - a), SLOT);
            group_down_host(static_cast<uint8_t*>(out) + DOWN);
            if (pwrite(fd, out, kStride, off_t(kHead + k * kStride)) != ssize_t(kStride)) failed = true;
            if (++done % 1024 == 0) std::fprintf(stderr, "m5repack: %zu of %zu experts\n", done.load(), ckpt.size());
        }
        std::free(in), std::free(out);
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();
    Head h{};
    std::memcpy(h.magic, kMagic, 8);
    h.version = kVersion, h.count = uint32_t(ckpt.size()), h.slot = SLOT, h.stride = kStride,
    h.print = fingerprint(ckpt);
    std::vector<uint8_t> head(kHead, 0);
    std::memcpy(head.data(), &h, sizeof h);
    const bool ok = !failed && pwrite(fd, head.data(), kHead, 0) == ssize_t(kHead) && fsync(fd) == 0;
    close(fd);
    if (!ok) {
        unlink(tmp.c_str());
        throw std::runtime_error("expert file " + path + ": reading the checkpoint or writing failed");
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("expert file: cannot rename " + tmp);
}

}  // namespace m5
