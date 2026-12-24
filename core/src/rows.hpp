// rows.hpp - rows of a table in a file, read many at once (io_uring, no library): a step's PLE rows that are not in
// the page cache load together instead of a page fault at a time.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct io_uring_sqe;
struct io_uring_cqe;

namespace q4 {

class RowReader {
public:
    /// The table of rows of row_bytes each that starts at byte `base` of the file at `path`. Throws std::runtime_error.
    RowReader(const std::string& path, uint64_t base, uint32_t row_bytes);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;
    /// Rows rows[0..n) into dst, one after another; returns once all are in, throws on a failed or short read.
    void read(const uint64_t* rows, int n, uint8_t* dst);
    /// Starts reading rows[0..n) into the page cache and returns at once (a hint: rows past what may be in flight are
    /// left out, and a failed one fails again when read).
    void prefetch(const uint64_t* rows, int n);

private:
    static constexpr unsigned kAhead = 128;  // prefetches in flight at most
    void enter(unsigned submit, unsigned wait);
    void put(unsigned at, uint64_t row, uint8_t* to, uint64_t tag);
    unsigned reap();  // takes every completion there is; the count of reads (not prefetches) among them
    int file_ = -1, ring_ = -1;
    uint64_t base_;
    uint32_t rb_;
    unsigned entries_ = 0, sq_mask_ = 0, cq_mask_ = 0;
    unsigned *sq_tail_ = nullptr, *sq_array_ = nullptr, *cq_head_ = nullptr, *cq_tail_ = nullptr;
    io_uring_sqe* sqes_ = nullptr;
    io_uring_cqe* cqes_ = nullptr;
    void *sq_ = nullptr, *cq_ = nullptr;
    size_t sq_len_ = 0, cq_len_ = 0, sqes_len_ = 0;
    unsigned ahead_ = 0, next_ = 0;  // prefetches in flight; the next one's scratch slot
    std::vector<uint8_t> scratch_;   // where prefetched rows land
};

}  // namespace q4
