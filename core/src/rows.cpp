#include "rows.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace q4 {
namespace {

constexpr unsigned kDepth = 256;  // reads in flight at most (a prompt window's 16 tokens x 16 rows)
constexpr uint64_t kRead = 0, kPrefetch = 1;

std::runtime_error fail(const std::string& what) {
    return std::runtime_error("rows: " + what + ": " + std::strerror(errno));
}

void* map(int ring, size_t len, off_t what) {
    void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, what);
    if (p == MAP_FAILED) throw fail("io_uring mmap");
    return p;
}

}  // namespace

RowReader::RowReader(const std::string& path, uint64_t base, uint32_t row_bytes)
    : base_(base), rb_(row_bytes), scratch_((size_t)kAhead * row_bytes) {
    file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_ < 0) throw fail("cannot open " + path);
    // a row is a few hundred bytes of a random page: no read-around on this descriptor (the weights' has its own)
    if (posix_fadvise(file_, 0, 0, POSIX_FADV_RANDOM) != 0) throw fail("posix_fadvise");
    io_uring_params p{};
    ring_ = (int)syscall(__NR_io_uring_setup, kDepth, &p);
    if (ring_ < 0) throw fail("io_uring_setup");
    sq_len_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_len_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) sq_len_ = cq_len_ = std::max(sq_len_, cq_len_);
    sq_ = map(ring_, sq_len_, IORING_OFF_SQ_RING);
    cq_ = single ? sq_ : map(ring_, cq_len_, IORING_OFF_CQ_RING);
    sqes_len_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = static_cast<io_uring_sqe*>(map(ring_, sqes_len_, IORING_OFF_SQES));
    char* s = static_cast<char*>(sq_);
    char* c = static_cast<char*>(cq_);
    entries_ = p.sq_entries;
    sq_tail_ = reinterpret_cast<unsigned*>(s + p.sq_off.tail);
    sq_mask_ = *reinterpret_cast<unsigned*>(s + p.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<unsigned*>(s + p.sq_off.array);
    cq_head_ = reinterpret_cast<unsigned*>(c + p.cq_off.head);
    cq_tail_ = reinterpret_cast<unsigned*>(c + p.cq_off.tail);
    cq_mask_ = *reinterpret_cast<unsigned*>(c + p.cq_off.ring_mask);
    cqes_ = reinterpret_cast<io_uring_cqe*>(c + p.cq_off.cqes);
}

RowReader::~RowReader() {
    if (sqes_ != nullptr) munmap(sqes_, sqes_len_);
    if (cq_ != nullptr && cq_ != sq_) munmap(cq_, cq_len_);
    if (sq_ != nullptr) munmap(sq_, sq_len_);
    if (ring_ >= 0) ::close(ring_);
    if (file_ >= 0) ::close(file_);
}

void RowReader::enter(unsigned submit, unsigned wait) {
    while (true) {
        const int r =
            (int)syscall(__NR_io_uring_enter, ring_, submit, wait, wait > 0 ? IORING_ENTER_GETEVENTS : 0u, nullptr, 0);
        if (r >= 0 && (unsigned)r == submit) return;
        if (r >= 0) throw std::runtime_error("rows: io_uring took " + std::to_string(r) + " of the reads");
        if (errno != EINTR) throw fail("io_uring_enter");
        submit = 0;  // a signal while waiting (a call that takes reads returns their count): wait again
    }
}

void RowReader::put(unsigned at, uint64_t row, uint8_t* to, uint64_t tag) {
    const unsigned i = at & sq_mask_;
    io_uring_sqe& e = sqes_[i];
    std::memset(&e, 0, sizeof e);
    e.opcode = IORING_OP_READ;
    e.fd = file_;
    e.off = base_ + row * rb_;
    e.addr = reinterpret_cast<uint64_t>(to);
    e.len = rb_;
    e.user_data = tag;
    sq_array_[i] = i;
}

unsigned RowReader::reap() {
    unsigned reads = 0, head = *cq_head_;
    const unsigned end = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    for (; head != end; ++head) {
        const io_uring_cqe& c = cqes_[head & cq_mask_];
        if (c.user_data == kPrefetch) {
            --ahead_;
        } else if (c.res != (int)rb_) {
            __atomic_store_n(cq_head_, head + 1, __ATOMIC_RELEASE);
            throw std::runtime_error("rows: a row read returned " + std::to_string(c.res) + " of " +
                                     std::to_string(rb_) + " bytes");
        } else {
            ++reads;
        }
    }
    __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    return reads;
}

void RowReader::read(const uint64_t* rows, int n, uint8_t* dst) {
    int sent = 0, got = 0;
    while (got < n) {
        unsigned tail = *sq_tail_, queued = 0;
        for (; sent < n && (unsigned)(sent - got) < entries_; ++sent, ++queued)
            put(tail++, rows[sent], dst + (size_t)sent * rb_, kRead);
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
        enter(queued, (unsigned)(sent - got));
        got += (int)reap();
    }
}

void RowReader::prefetch(const uint64_t* rows, int n) {
    reap();
    n = std::min(n, (int)(kAhead - ahead_));
    if (n <= 0) return;
    unsigned tail = *sq_tail_;
    for (int i = 0; i < n; ++i, ++next_)
        put(tail++, rows[i], scratch_.data() + (size_t)(next_ % kAhead) * rb_, kPrefetch);
    __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
    enter((unsigned)n, 0);
    ahead_ += (unsigned)n;
}

}  // namespace q4
