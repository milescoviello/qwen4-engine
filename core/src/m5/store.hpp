// all calls come from one thread; the workers only fill RAM slots and queue uploads
#pragma once
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace m5 {

struct Part {
    int fd;
    uint64_t off, bytes;
};

int64_t meminfo_mib(const char* field);

enum class Lost : uint8_t { other, prompt_recycled, prompt_took, decode_took, given_back, count };

struct StoreStats {
    uint64_t vram_hits = 0, ram_hits = 0, disk_reads = 0, uploads = 0, demotions = 0, ram_given_back = 0;
    uint64_t disk_rereads = 0;
    uint64_t rereads_after[size_t(Lost::count)] = {};
    uint64_t bank_ram = 0;
};

class Store {
public:
    Store(int keys, std::vector<std::array<Part, 4>> src, uint8_t* vram, int resident, int bank, uint64_t ram_bytes,
          int64_t ram_keep_mib, int threads, const uint32_t* uses);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    void begin_step();
    const uint8_t* vram(int key);
    const uint8_t* ram(int key);
    const uint8_t* ram_at(int key, bool& ready);
    void ram_wait(int key);
    void prefetch_ram(int key);
    const uint8_t* vram_kept(int key);
    void vram_table(const uint8_t** out);
    void prefetch_layer(int k0, int k1);
    bool in_ram(int key) const { return ram_of_[key] >= 0; }
    bool ready_in_ram(int key) const {
        const int r = ram_of_[key];
        return r >= 0 && rready_[r].load(std::memory_order_acquire);
    }
    bool promote(int key);
    void hit(int key) { heat_[key] += gain_; }
    void tick(int n);
    void seed_heat();
    void set_heat(int half_life, double margin) { half_life_ = half_life, margin_ = margin; }
    void set_grouped_source() { grouped_src_ = true; }
    const uint8_t* bank(int key);
    void fence(cudaStream_t st);
    /// between steps, never while another call runs
    bool keep_ram(int64_t keep_mib, bool grow);
    void wait(cudaStream_t st);
    int resident_slots() const { return live_res_; }
    /// between steps, after wait(): the copy stream must be done before the slots' memory is taken
    void set_resident(int n);
    /// between steps, after wait()
    void lend(bool on);
    void hold(int from, int to);
    /// between steps
    void reinstate();
    bool lent() const { return lent_; }
    /// resident slots below n are stable (no prompt takes them back): RAM drops their experts' copies first, keeping
    /// room for experts that are not in VRAM (all the pool's slots until set)
    void set_stable(int n) { stable_ = n; }
    void set_keep_copies(bool keep) { keep_copies_ = keep; }
    void set_prompt(bool on) { prompt_ = on; }
    void set_cold_cap(int cap) { cold_cap_ = cap; }
    void prompt_pos(int key, int pos) { ppos_[key] = pos; }
    int vram_slots() const { return live_res_ + (lent_ ? nbank_ : 0); }
    int ram_slots() const { return live_.load(std::memory_order_relaxed); }
    int tiers(uint8_t* out, int cap) const;
    const StoreStats& stats() const { return stats_; }

private:
    struct Lru {
        std::list<int> order;  // least recent first
        std::vector<std::list<int>::iterator> pos;
        std::vector<int> owner;
        std::vector<uint64_t> stamp;
        void init(int n);
        void touch(int s) { order.splice(order.end(), order, pos[s]); }
        template <class Score>
        int pick(uint64_t step, const std::vector<int>& busy, Score score) const;
        int any(uint64_t step, const std::vector<int>& busy) const {
            for (int s : order)
                if (stamp[s] != step && busy[s] == 0) return s;
            return -1;
        }
    };
    struct Read {
        int key, ram, piece, pieces;
        bool regroup = false;
    };
    static constexpr int GPARTS = 8;
    // a decoding step's read is split into PIECES parallel reads: through the filesystem one expert comes in 1.44 ms
    // so (1.68 ms in 4, 2.52 ms whole); streamed reads (a prompt's) stay whole, which the disk serves fastest in bulk
    // (5.2 GiB/s with 12 or more in flight, 4.2-4.8 in pieces)
    static constexpr int PIECES = 8;

    // a RAM slot holds the page-aligned stretch of the checkpoint around its expert (read with O_DIRECT); the expert
    // starts at the slot plus its offset within a page
    uint8_t* ram_base(int r) const { return chunks_[r / per_chunk_] + uint64_t(r % per_chunk_) * rstride_; }
    uint8_t* ram_ptr(int r) const { return ram_base(r) + src_[rlru_.owner[r]][0].off % kPage; }
    static constexpr uint64_t kPage = 4096;
    int alloc_ram(int key, bool cold);
    int cold_victim();
    int copy_victim();
    bool add_chunk(int c);
    bool drop_chunk(int c);
    int ram_slot(int key, bool cold = false);
    void demote(int key, int s);
    static void CUDART_CB demoted(void* p);
    void upload(int r, uint8_t* dst, std::atomic<bool>* flag, int vslot);
    bool vram_done(int s);
    void vram_new(int s);
    void upload_when_read(int r, uint8_t* dst, std::atomic<bool>* flag, int vslot);
    void work();
    void read_done(const Read& j, bool ok);
    uint8_t* res_ptr(int s) const { return vram_ + uint64_t(s < nres_ ? nbank_ + s : s - nres_) * slot_; }
    void read_piece(const Read& j);

    std::vector<std::array<Part, 4>> src_;
    const uint32_t* uses_;
    uint64_t slot_, rstride_;
    uint8_t* vram_;
    int nres_, nbank_, nram_, per_chunk_ = 0, bank_next_ = 0;
    int live_res_ = 0;
    bool lent_ = false;
    int stable_ = 1 << 30;
    int scan_ = 0;
    bool keep_copies_ = true;
    bool dry_ = false;
    std::vector<std::pair<int, int>> held_;
    std::vector<char> taken_;
    std::vector<uint8_t*> chunks_;
    std::atomic<int> live_{0};
    std::vector<int> vram_of_, ram_of_;
    std::vector<uint8_t> was_ram_, lost_;
    std::vector<int> ppos_;
    Lru vlru_, rlru_;
    std::unique_ptr<std::atomic<bool>[]> vready_, rready_;
    std::vector<cudaEvent_t> vev_;
    std::vector<uint8_t> vdone_;
    std::vector<int> rbusy_, vbusy_;
    struct Up {
        uint8_t* dst;
        std::atomic<bool>* flag;
        int vslot;
    };
    std::vector<std::vector<Up>> waiting_;
    std::vector<uint8_t> copying_;  // RAM slot -> filled by a copy down on the copy stream (an upload queued
                                    // behind it waits for nothing)
    std::vector<int> left_;
    std::vector<uint8_t> failed_;
    bool grouped_src_ = false;
    std::vector<uint8_t*> staged_;
    std::vector<std::unique_ptr<uint8_t[]>> stages_;
    std::vector<uint8_t*> stages_free_;
    std::vector<cudaEvent_t> rev_;
    uint64_t step_ = 1;
    static constexpr double kStallPct = 10.0;
    std::chrono::steady_clock::time_point calm_until_{};
    bool prompt_ = false;
    int cold_cap_ = 0, ncold_ = 0;
    std::vector<uint8_t> cold_;
    std::vector<uint32_t> cold_gen_;
    std::deque<std::pair<int, uint32_t>> cold_order_;
    std::vector<double> heat_;  // in units of gain_ (a hit now adds gain_, which doubles every half_life tokens)
    double gain_ = 1;
    int half_life_ = 1024;
    double margin_ = 1.15;
    cudaStream_t copy_ = nullptr;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    std::deque<Read> queue_;
    int pending_ = 0, pending_up_ = 0;
    bool stop_ = false;
    std::string error_;
    StoreStats stats_;
};

struct PromptReads {
    explicit PromptReads(Store& s) : store(s) { store.set_prompt(true); }
    ~PromptReads() { store.set_prompt(false); }
    PromptReads(const PromptReads&) = delete;
    PromptReads& operator=(const PromptReads&) = delete;
    Store& store;
};

}  // namespace m5
