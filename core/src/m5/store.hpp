// store.hpp - where the routed experts live: VRAM (a resident set the decoding steps keep, by recent use, and a bank a
// prompt's layer streams its other experts through), pinned RAM (a cache of the recently used ones, read by the CPU
// and uploaded to VRAM without a copy), and the checkpoint (read into RAM by worker threads). A key is
// moe layer * 512 + expert. All calls come from one thread; the workers only fill RAM slots and queue uploads.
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

/// where one of an expert's tensors is in the checkpoint: its shard (open with O_DIRECT), offset and size
struct Part {
    int fd;
    uint64_t off, bytes;
};

/// a /proc/meminfo field ("MemAvailable", "MemTotal") in MiB, -1 when it cannot be read
int64_t meminfo_mib(const char* field);

struct StoreStats {
    uint64_t vram_hits = 0, ram_hits = 0, disk_reads = 0, uploads = 0, demotions = 0, ram_given_back = 0;
    uint64_t disk_rereads = 0;  // disk reads of experts RAM had held before
    uint64_t bank_ram = 0;      // a prompt's experts uploaded to the bank from RAM (ram_hits: the CPU's at decode)
};

class Store {
public:
    /// src[key] gives where an expert's four tensors are in the checkpoint; the VRAM pool holds `resident` + `bank`
    /// slots; pinned RAM up to ram_bytes, as much of it at the start as leaves the system ram_keep_mib available;
    /// uses[key] (kept up to date by the caller) is how often each expert is routed to, for VRAM evictions
    Store(int keys, std::vector<std::array<Part, 4>> src, uint8_t* vram, int resident, int bank, uint64_t ram_bytes,
          int64_t ram_keep_mib, int threads, const uint32_t* uses);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    /// a new layer step: what it uses is not evicted until the next one
    void begin_step();
    /// the expert's resident VRAM slot when its upload is queued, else nullptr
    const uint8_t* vram(int key);
    /// the expert in RAM: its read starts if it is not there; the host copy once read (blocks until then)
    const uint8_t* ram(int key);
    /// ram() without the wait: where the host copy is (whole once ram_wait returns) and whether it is whole now
    const uint8_t* ram_at(int key, bool& ready);
    /// blocks until the expert's host copy (from ram_at, in this step) is whole
    void ram_wait(int key);
    /// starts reading the expert into RAM if it is in neither RAM nor flight
    void prefetch_ram(int key);
    /// the expert's VRAM slot if its upload is done (kept from eviction in this step, no other effect), else null
    const uint8_t* vram_kept(int key);
    /// every expert's VRAM slot by key (null where it is not there or its upload is not done): what a decoding step
    /// that does not wait for the host reads
    void vram_table(const uint8_t** out);
    /// starts reading into RAM every expert of keys [k0, k1) that is in neither VRAM nor RAM (a prompt span's next
    /// layer, read while this one computes)
    void prefetch_layer(int k0, int k1);
    bool in_ram(int key) const { return ram_of_[key] >= 0; }
    /// the expert into a resident VRAM slot in the background (from RAM, once read), if it is hotter than the one it
    /// would push out (see hit); whether it is resident (or on its way) now
    bool promote(int key);
    /// a decoding token routed to the expert: its heat, a count that halves every half_life decoded tokens, goes up by
    /// one. An expert takes a resident VRAM slot once it has two hits' worth and 15% more than the slot's expert; RAM
    /// gives up its coldest first (after what VRAM holds)
    void hit(int key) { heat_[key] += gain_; }
    /// n more decoded tokens
    void tick(int n);
    /// heat at start from the long-term counts (uses), the most used worth one hit: the session's own hits soon decide
    void seed_heat();
    /// heat halving every half_life decoded tokens (1024); a promotion needs margin times the slot's expert's (1.15)
    void set_heat(int half_life, double margin) { half_life_ = half_life, margin_ = margin; }
    /// the sources (an expert file) hold each down projection in the grouped order: reads take it as it is (call
    /// before the first read)
    void set_grouped_source() { grouped_src_ = true; }
    /// a bank slot holding the expert for this step (uploaded from RAM, read from the checkpoint first if needed)
    const uint8_t* bank(int key);
    /// st waits for the uploads queued so far
    void fence(cudaStream_t st);
    /// while the system has less than keep_mib of RAM available, gives back pinned RAM a GiB chunk at a time (its
    /// experts dropped from RAM); with grow, takes a chunk back when two more than the floor are available. Between
    /// steps, never while another call runs
    void keep_ram(int64_t keep_mib, bool grow);
    /// every upload asked for so far queued (the reads they need done; other reads may go on), then st waits for them
    void wait(cudaStream_t st);
    /// resident VRAM slots in use (the pool's bank slots come first, then these)
    int resident_slots() const { return live_res_; }
    /// n resident slots in use, at most the pool's. Fewer: the experts past n leave VRAM (copied down to RAM unless it
    /// holds them; the copy stream must be done before that memory is taken); more: empty slots come back. Between
    /// steps, after wait()
    void set_resident(int n);
    /// the bank's slots lent to the resident set (decoding: more experts in VRAM) or taken back for a prompt span
    /// (their experts leave VRAM, copied down to RAM unless it holds them). Between steps, after wait()
    void lend(bool on);
    /// the experts in resident slots [from, to), remembered before those slots are given up (set_resident), so that
    /// reinstate() puts the same experts back
    void hold(int from, int to);
    /// the remembered experts back into their slots, those slots that are in use again (uploaded from RAM, read first
    /// if RAM gave them up); the rest stay remembered until their slots are. Between steps
    void reinstate();
    bool lent() const { return lent_; }
    /// resident slots below n are stable (no prompt takes them back): RAM drops their experts' copies first, keeping
    /// room for experts that are not in VRAM (all the pool's slots until set)
    void set_stable(int n) { stable_ = n; }
    /// false: a RAM copy of any expert in VRAM goes first when a RAM slot is needed (true: only a stable resident
    /// expert's; the top slots a long prompt's workspaces borrow and the lent bank keep theirs)
    void set_keep_copies(bool keep) { keep_copies_ = keep; }
    /// while a prompt reads, the RAM slots its reads take are cold; at most cap of them at a time (0: no limit), past
    /// that a read takes the oldest cold slot, so a prompt cannot push out what decoding keeps in RAM
    void set_prompt(bool on) { prompt_ = on; }
    void set_cold_cap(int cap) { cold_cap_ = cap; }
    /// resident VRAM slots in use, the lent bank's included
    int vram_slots() const { return live_res_ + (lent_ ? nbank_ : 0); }
    int ram_slots() const { return live_.load(std::memory_order_relaxed); }
    /// where each expert is now: 0 a resident VRAM slot, 1 that and a RAM slot, 2 a RAM slot, 3 only the checkpoint;
    /// up to cap of them into out, by key; how many keys there are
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
    };
    struct Read {
        int key, ram, piece, pieces;
        bool regroup = false;  // a part (piece of pieces) of a decoding read's regrouping, from its staging copy
    };
    // a decoding read's down projection is regrouped by GPARTS workers at once from a staging copy (a prompt's reads
    // regroup on their one worker)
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
    int cold_victim();       // the oldest cold RAM slot nothing in flight or in this step uses, else -1 (under mu_)
    int copy_victim();       // a RAM slot holding a copy of an expert in a stable resident slot, else -1 (under mu_)
    bool add_chunk(int c);   // pins RAM chunk c and frees its slots; false when it cannot be pinned
    bool drop_chunk(int c);  // gives chunk c back; false when a read or upload still uses it
    int ram_slot(int key, bool cold = false);  // the expert's RAM slot, its read started if it is new there
    void demote(int key, int s);
    static void CUDART_CB demoted(void* p);
    void upload(int r, uint8_t* dst, std::atomic<bool>* flag, int vslot);
    bool vram_done(int s);  // resident slot s's upload is queued and done on the copy stream
    void vram_new(int s);   // resident slot s takes a new expert (or none): not ready, not done
    void upload_when_read(int r, uint8_t* dst, std::atomic<bool>* flag, int vslot);
    void work();
    void read_done(const Read& j, bool ok);
    // resident slot s: the pool's past the bank, then (from nres_) the bank's own slots while they are lent
    uint8_t* res_ptr(int s) const { return vram_ + uint64_t(s < nres_ ? nbank_ + s : s - nres_) * slot_; }
    void read_piece(const Read& j);

    std::vector<std::array<Part, 4>> src_;
    const uint32_t* uses_;
    uint64_t slot_, rstride_;
    uint8_t* vram_;
    int nres_, nbank_, nram_, per_chunk_ = 0, bank_next_ = 0;  // nram_: RAM slots there is room for
    int live_res_ = 0;                                         // resident slots in use (nres_: the pool's)
    bool lent_ = false;                                        // the bank's slots serve as resident slots
    int stable_ = 1 << 30;                                     // resident slots below it are stable (set_stable)
    int scan_ = 0;                                             // where the last search for a copy to drop stopped
    bool keep_copies_ = true;                                  // set_keep_copies
    bool dry_ = false;                                         // that search found none (until a promotion)
    std::vector<std::pair<int, int>> held_;                    // (slot, expert) given up for a prompt (hold)
    std::vector<uint8_t*> chunks_;                             // a GiB of RAM slots each, nullptr when given back
    std::atomic<int> live_{0};                                 // RAM slots in pinned chunks
    std::vector<int> vram_of_, ram_of_;
    std::vector<uint8_t> was_ram_;  // by key: RAM has held it
    Lru vlru_, rlru_;
    std::unique_ptr<std::atomic<bool>[]> vready_, rready_;  // a slot's upload queued (VRAM), its read done (RAM)
    std::vector<cudaEvent_t> vev_;                          // a resident VRAM slot's last upload
    std::vector<uint8_t> vdone_;                            // that upload done
    std::vector<int> rbusy_,
        vbusy_;  // reads and uploads in flight that use a RAM / resident VRAM slot (-1: not pinned)
    struct Up {
        uint8_t* dst;
        std::atomic<bool>* flag;
        int vslot;
    };
    std::vector<std::vector<Up>> waiting_;  // RAM slot -> uploads to queue once its read is done
    std::vector<uint8_t> copying_;          // RAM slot -> filled by a copy down on the copy stream (an upload queued
                                            // behind it waits for nothing)
    std::vector<int> left_;                 // RAM slot -> pieces of its read not yet in
    std::vector<uint8_t> failed_;           // RAM slot -> a piece of its read failed
    bool grouped_src_ = false;
    std::vector<uint8_t*> staged_;  // RAM slot -> the staging copy its regrouping reads, while it runs
    std::vector<std::unique_ptr<uint8_t[]>> stages_;  // staging copies (DOWNB each), stages_free_ the idle ones
    std::vector<uint8_t*> stages_free_;
    std::vector<cudaEvent_t> rev_;  // a RAM slot's last upload
    uint64_t step_ = 1;
    static constexpr int64_t kSwapPages = 4096;  // 16 MiB swapped out between two looks
    int64_t swap_seen_ = -1;
    std::chrono::steady_clock::time_point calm_until_{};
    bool prompt_ = false;
    int cold_cap_ = 0, ncold_ = 0;
    std::vector<uint8_t> cold_;       // by RAM slot: a prompt's read took it and decoding has not used it since
    std::vector<uint32_t> cold_gen_;  // by RAM slot: which of cold_order_'s entries for it is current
    std::deque<std::pair<int, uint32_t>> cold_order_;  // cold slots, oldest first
    std::vector<double> heat_;  // in units of gain_ (a hit now adds gain_, which doubles every half_life tokens)
    double gain_ = 1;
    int half_life_ = 1024;
    double margin_ = 1.15;
    cudaStream_t copy_ = nullptr;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    std::deque<Read> queue_;
    int pending_ = 0, pending_up_ = 0;  // jobs in flight; uploads waiting for their read
    bool stop_ = false;
    std::string error_;
    StoreStats stats_;
};

/// a prompt's reads for as long as it lives (Store::set_prompt)
struct PromptReads {
    explicit PromptReads(Store& s) : store(s) { store.set_prompt(true); }
    ~PromptReads() { store.set_prompt(false); }
    PromptReads(const PromptReads&) = delete;
    PromptReads& operator=(const PromptReads&) = delete;
    Store& store;
};

}  // namespace m5
