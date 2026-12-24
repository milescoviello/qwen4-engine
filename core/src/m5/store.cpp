#include "store.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "cpuexp.hpp"
#include "geo.hpp"

namespace m5 {

using namespace geo;

int64_t meminfo_mib(const char* field) {
    std::ifstream f("/proc/meminfo");
    std::string line, want = std::string(field) + ":";
    while (std::getline(f, line))
        if (line.compare(0, want.size(), want) == 0) return std::atoll(line.c_str() + want.size()) / 1024;
    return -1;
}

double memory_stall() {
    std::ifstream f("/proc/pressure/memory");
    std::string some, avg10;
    if (!(f >> some >> avg10) || avg10.compare(0, 6, "avg10=") != 0) return 0;
    return std::atof(avg10.c_str() + 6);
}

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr uint64_t kChunk = 1ull << 30;
constexpr uint64_t kHuge = 2ull << 20;
constexpr int64_t kHugeLeftForDesktop = 256;

uint8_t* pinned_chunk() {
    void* p = std::aligned_alloc(kHuge, kChunk);
    if (p == nullptr) return nullptr;
    std::ifstream buddyinfo("/proc/buddyinfo");
    const int64_t free_blocks = huge_blocks(buddyinfo, uint64_t(sysconf(_SC_PAGESIZE)));
    const int64_t huge = std::clamp<int64_t>(free_blocks - kHugeLeftForDesktop, 0, int64_t(kChunk / kHuge));
    if (huge > 0) madvise(p, uint64_t(huge) * kHuge, MADV_HUGEPAGE);
    std::memset(p, 0, kChunk);
    if (cudaHostRegister(p, kChunk, cudaHostRegisterDefault) != cudaSuccess) {
        cudaGetLastError();
        std::free(p);
        return nullptr;
    }
    return static_cast<uint8_t*>(p);
}

void free_chunk(uint8_t* p) {
    cudaHostUnregister(p);
    std::free(p);
}

}  // namespace

int64_t huge_blocks(std::istream& buddyinfo, uint64_t page) {
    std::string line, word;
    uint64_t bytes = 0;
    while (std::getline(buddyinfo, line)) {
        std::istringstream s(line);
        for (int i = 0; i < 4; ++i) s >> word;
        uint64_t n;
        for (int order = 0; s >> n; ++order)
            if ((page << order) >= kHuge) bytes += n * (page << order);
    }
    return int64_t(bytes / kHuge);
}

void Store::Lru::init(int n) {
    order.clear();
    pos.resize(n);
    for (int s = 0; s < n; ++s) pos[s] = order.insert(order.end(), s);
    owner.assign(n, -1);
    stamp.assign(n, 0);
}

template <class Score>
int Store::Lru::pick(uint64_t step, const std::vector<int>& busy, Score score, const std::vector<uint8_t>* skip) const {
    int best = -1, seen = 0;
    using V = decltype(score(0));
    V bs = std::numeric_limits<V>::max();
    for (auto it = order.begin(); it != order.end() && seen < 32; ++it) {
        int s = *it;
        if (stamp[s] == step || busy[s] != 0 || (skip && (*skip)[s])) continue;
        if (owner[s] < 0) return s;
        ++seen;
        V v = score(owner[s]);
        if (v < bs) bs = v, best = s;
    }
    return best;
}

Store::Store(int keys, std::vector<std::array<Part, 4>> src, uint8_t* vram, int resident, int bank, uint64_t ram_bytes,
             int64_t ram_keep_mib, int threads, const uint32_t* uses)
    : src_(std::move(src)),
      uses_(uses),
      slot_(SLOT),
      rstride_((SLOT + 2 * kPage + kPage - 1) / kPage * kPage),
      vram_(vram),
      nres_(resident),
      nbank_(bank),
      vram_of_(keys, -1),
      ram_of_(keys, -1),
      was_ram_(keys, 0),
      lost_(keys, 0),
      ppos_(keys, -1),
      heat_(keys, 0.0) {
    for (auto& p : src_)
        for (int i = 0; i < 3; ++i)
            if (p[i].fd != p[i + 1].fd || p[i].off + p[i].bytes != p[i + 1].off)
                throw std::runtime_error("an expert's tensors are not contiguous in the checkpoint");
    per_chunk_ = int(kChunk / rstride_);
    nram_ = int(ram_bytes / rstride_);
    chunks_.assign((nram_ + per_chunk_ - 1) / per_chunk_, nullptr);
    vlru_.init(nres_ + nbank_);
    rlru_.init(nram_);
    vready_ = std::make_unique<std::atomic<bool>[]>(nres_ + nbank_);
    for (int i = 0; i < nres_ + nbank_; ++i) vready_[i] = false;
    vbusy_.assign(nres_ + nbank_, 0);
    vdone_.assign(nres_ + nbank_, 0);
    vev_.resize(nres_ + nbank_);
    for (int s = nres_; s < nres_ + nbank_; ++s) vbusy_[s] = -1;
    taken_.assign(nbank_, 1);
    lend(true);
    live_res_ = nres_;
    rready_ = std::make_unique<std::atomic<bool>[]>(nram_);
    for (int i = 0; i < nram_; ++i) rready_[i] = false;
    rbusy_.assign(nram_, -1);
    rev_.resize(nram_);
    waiting_.resize(nram_);
    copying_.assign(nram_, 0);
    left_.assign(nram_, 0);
    failed_.assign(nram_, 0);
    staged_.assign(nram_, nullptr);
    ck(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "copy stream");
    for (auto& e : rev_) {
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(e, copy_), "event");
    }
    for (auto& e : vev_) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    for (size_t c = 0; c < chunks_.size(); ++c) {
        int64_t avail = meminfo_mib("MemAvailable");
        if (avail < 0 || avail - int64_t(kChunk >> 20) < ram_keep_mib) break;
        if (live_ >= 3 * NE && memory_stall() >= kStallPct) break;
        if (!add_chunk(int(c))) break;
    }
    if (live_ < NE) throw std::runtime_error("pinned RAM for the expert cache: less than one layer's experts");
    for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { work(); });
}

Store::~Store() {
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    done_.notify_all();
    for (auto& t : threads_) t.join();
    cudaStreamSynchronize(copy_);
    for (auto e : rev_) cudaEventDestroy(e);
    for (auto e : vev_) cudaEventDestroy(e);
    for (uint8_t* c : chunks_)
        if (c) free_chunk(c);
    cudaStreamDestroy(copy_);
}

void Store::tick(int n) {
    gain_ *= std::exp2(double(n) / half_life_);
    if (gain_ < 1e100) return;
    for (double& h : heat_) h /= gain_;
    gain_ = 1;
}

void Store::seed_heat() {
    uint32_t top = 1;
    for (size_t k = 0; k < heat_.size(); ++k) top = std::max(top, uses_[k]);
    for (size_t k = 0; k < heat_.size(); ++k) heat_[k] = gain_ * uses_[k] / top;
}

void Store::set_resident(int n) {
    if (n < 0 || n > nres_) throw std::runtime_error("expert store: resident slots past the pool");
    for (int s = n; s < live_res_; ++s) {
        if (vbusy_[s] > 0) throw std::runtime_error("expert store: a resident slot given back while an upload waits");
        if (vlru_.owner[s] >= 0) demote(vlru_.owner[s], s);
        vlru_.owner[s] = -1;
        vram_new(s);
        vbusy_[s] = -1;
    }
    for (int s = live_res_; s < n; ++s) {
        vlru_.owner[s] = -1;
        vlru_.stamp[s] = 0;
        vbusy_[s] = 0;
        vlru_.order.splice(vlru_.order.begin(), vlru_.order, vlru_.pos[s]);
    }
    live_res_ = n;
}

void Store::lend(bool on) {
    if (on == lent_) return;
    for (int s = nres_; s < nres_ + nbank_; ++s) {
        if (on) {
            vbusy_[s] = 0;
            if (!taken_[s - nres_]) continue;
            vlru_.owner[s] = -1;
            vlru_.stamp[s] = 0;
            vlru_.order.splice(vlru_.order.begin(), vlru_.order, vlru_.pos[s]);
            continue;
        }
        if (vbusy_[s] > 0) throw std::runtime_error("expert store: a lent slot taken back while an upload waits");
        vbusy_[s] = -1;
        taken_[s - nres_] = 0;
    }
    lent_ = on;
    if (on) reinstate();
}

void Store::hold(int from, int to) {
    for (int s = from; s < to; ++s)
        if (vlru_.owner[s] >= 0) held_.push_back({s, vlru_.owner[s]});
}

void Store::reinstate() {
    std::vector<std::pair<int, int>> later;
    for (auto [s, key] : held_) {
        const bool open = s < nres_ ? s < live_res_ : lent_;
        if (!open) {
            later.push_back({s, key});
            continue;
        }
        if (vlru_.owner[s] >= 0 || vram_of_[key] >= 0 || vbusy_[s] != 0) continue;
        vlru_.touch(s);
        vlru_.owner[s] = key;
        vram_of_[key] = s;
        vlru_.stamp[s] = step_;
        vram_new(s);
        upload_when_read(ram_slot(key), res_ptr(s), &vready_[s], s);
    }
    held_ = std::move(later);
}

void Store::begin_step() {
    ++step_;
    bank_next_ = 0;
}

const uint8_t* Store::vram(int key) {
    int s = vram_of_[key];
    if (s < 0 || !vready_[s].load(std::memory_order_acquire)) return nullptr;
    vlru_.stamp[s] = step_;
    vlru_.touch(s);
    ++stats_.vram_hits;
    return res_ptr(s);
}

int Store::tiers(uint8_t* out, int cap) const {
    const int n = (int)vram_of_.size();
    for (int k = 0; k < std::min(n, cap); ++k)
        out[k] = vram_of_[k] >= 0 ? (ram_of_[k] >= 0 ? 1 : 0) : ram_of_[k] >= 0 ? 2 : 3;
    return n;
}

// a copy in RAM of an expert in a stable resident slot is worth nothing until that slot gives it up: such slots go
// first (scanned on from where the last search stopped; none found, none sought until the next promotion)
int Store::copy_victim() {
    if (dry_) return -1;
    for (int i = 0; i < nram_; ++i) {
        scan_ = scan_ + 1 < nram_ ? scan_ + 1 : 0;
        const int r = scan_, k = rlru_.owner[r];
        if (k >= 0 && rbusy_[r] == 0 && rlru_.stamp[r] != step_ && vram_of_[k] >= 0 &&
            (!keep_copies_ || (vram_of_[k] < stable_ && vram_of_[k] < nres_)))
            return r;
    }
    dry_ = true;
    return -1;
}

int Store::cold_victim() {
    while (!cold_order_.empty()) {
        const auto [s, gen] = cold_order_.front();
        if (cold_[s] && cold_gen_[s] == gen) break;
        cold_order_.pop_front();
    }
    auto best = cold_order_.end();
    for (auto it = cold_order_.begin(); it != cold_order_.end(); ++it) {
        const auto [s, gen] = *it;
        if (!cold_[s] || cold_gen_[s] != gen || rbusy_[s] != 0 || rlru_.stamp[s] == step_) continue;
        if (best == cold_order_.end() || ppos_[rlru_.owner[s]] < ppos_[rlru_.owner[best->first]]) best = it;
    }
    if (best == cold_order_.end()) return -1;
    const int s = best->first;
    cold_order_.erase(best);
    return s;
}

int Store::free_slot() {
    while (!free_ram_.empty()) {
        const int s = free_ram_.back();
        free_ram_.pop_back();
        if (rlru_.owner[s] < 0 && rbusy_[s] == 0) return s;
    }
    return -1;
}

int Store::alloc_ram(int key, bool cold) {
    int r;
    Lost why = Lost::other;
    {
        std::unique_lock<std::mutex> g(mu_);
        if (cold_.size() < rlru_.owner.size()) cold_.resize(rlru_.owner.size(), 0), cold_gen_.resize(cold_.size(), 0);
        for (int tries = 0;; ++tries) {
            r = free_slot();
            const bool fresh = r >= 0;
            if (!fresh) r = copy_victim();
            const bool copy = !fresh && r >= 0;
            const bool capped = cold_cap_ > 0, grow = cold && capped && ncold_ < cold_cap_;
            if (r < 0 && capped && !grow) r = cold_victim();
            if (r < 0)
                r = rlru_.pick(
                    step_, rbusy_, [&](int k) { return vram_of_[k] >= 0 ? -1.0 : heat_[k]; }, grow ? &cold_ : nullptr);
            if (r < 0) r = rlru_.any(step_, rbusy_);
            if (r >= 0) {
                if (!copy)
                    why = !(cold || prompt_) ? Lost::decode_took : cold_[r] ? Lost::prompt_recycled : Lost::prompt_took;
                break;
            }
            if (tries == 5000) throw std::runtime_error("expert store: every RAM slot is in use");
            g.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            g.lock();
        }
        rlru_.touch(r);
        rbusy_[r] = 1;
        if (cold_[r]) cold_[r] = 0, --ncold_;
        if (cold) cold_[r] = 1, ++ncold_, cold_order_.push_back({r, ++cold_gen_[r]});
    }
    if (rlru_.owner[r] >= 0) ram_of_[rlru_.owner[r]] = -1, lost_[rlru_.owner[r]] = uint8_t(why);
    ck(cudaEventSynchronize(rev_[r]), "RAM slot");
    rlru_.owner[r] = key;
    ram_of_[key] = r;
    rlru_.stamp[r] = step_;
    rready_[r].store(false, std::memory_order_relaxed);
    copying_[r] = 0;
    return r;
}

// cold: a prompt's one pass over the expert, which goes to the cold end of the RAM order (a prompt's scan over every
// expert would otherwise push out the ones decoding keeps coming back to)
int Store::ram_slot(int key, bool cold) {
    cold = cold || prompt_;
    int r = ram_of_[key];
    if (r >= 0) {
        rlru_.stamp[r] = step_;
        if (!cold) rlru_.touch(r);
        if (!cold && r < int(cold_.size()) && cold_[r]) cold_[r] = 0, --ncold_;
        return r;
    }
    r = alloc_ram(key, cold);
    if (cold) rlru_.order.splice(rlru_.order.begin(), rlru_.order, rlru_.pos[r]);
    ++stats_.disk_reads;
    if (was_ram_[key]) ++stats_.disk_rereads, ++stats_.rereads_after[lost_[key]];
    was_ram_[key] = 1;
    {
        std::lock_guard<std::mutex> g(mu_);
        const int pieces = cold ? 1 : PIECES;
        for (int i = 0; i < pieces; ++i) queue_.push_back({key, r, i, pieces});
        left_[r] = pieces;
        failed_[r] = 0;
        ++pending_;
    }
    cv_.notify_all();
    return r;
}

void Store::upload(int r, uint8_t* dst, std::atomic<bool>* flag, int vslot) {
    ck(cudaMemcpyAsync(dst, ram_ptr(r), slot_, cudaMemcpyHostToDevice, copy_), "upload");
    ck(cudaEventRecord(rev_[r], copy_), "event");
    if (vslot >= 0) ck(cudaEventRecord(vev_[vslot], copy_), "event");
    if (flag) flag->store(true, std::memory_order_release);
}

void Store::vram_new(int s) {
    vready_[s].store(false, std::memory_order_relaxed);
    vdone_[s] = 0;
}

bool Store::vram_done(int s) {
    if (vdone_[s]) return true;
    if (!vready_[s].load(std::memory_order_acquire)) return false;
    const cudaError_t e = cudaEventQuery(vev_[s]);
    if (e == cudaErrorNotReady) return false;
    ck(e, "upload");
    vdone_[s] = 1;
    return true;
}

void Store::vram_table(const uint8_t** out) {
    const int n = int(vram_of_.size());
    for (int k = 0; k < n; ++k) {
        const int s = vram_of_[k];
        out[k] = s >= 0 && vram_done(s) ? res_ptr(s) : nullptr;
    }
}

void Store::upload_when_read(int r, uint8_t* dst, std::atomic<bool>* flag, int vslot) {
    ++stats_.uploads;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!rready_[r].load(std::memory_order_acquire) && !copying_[r]) {
            ++rbusy_[r];
            if (vslot >= 0) ++vbusy_[vslot];
            waiting_[r].push_back({dst, flag, vslot});
            ++pending_;
            ++pending_up_;
            return;
        }
    }
    upload(r, dst, flag, vslot);
}

const uint8_t* Store::ram(int key) {
    bool ready;
    const uint8_t* p = ram_at(key, ready);
    if (!ready) ram_wait(key);
    return p;
}

const uint8_t* Store::ram_at(int key, bool& ready) {
    const int r = ram_slot(key);
    ready = rready_[r].load(std::memory_order_acquire);
    if (ready) ++stats_.ram_hits;
    return ram_ptr(r);
}

void Store::ram_wait(int key) {
    const int r = ram_of_[key];
    if (r < 0) throw std::runtime_error("expert store: waited for an expert that has no RAM slot");
    std::unique_lock<std::mutex> g(mu_);
    done_.wait(g, [&] { return rready_[r].load(std::memory_order_acquire) || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error("expert reads: " + error_);
}

void Store::prefetch_layer(int k0, int k1) {
    for (int k = k0; k < k1; ++k)
        if (vram_of_[k] < 0 && ram_of_[k] < 0) ram_slot(k, true);
}

void Store::prefetch_ram(int key) {
    ram_slot(key);
}

const uint8_t* Store::vram_kept(int key) {
    const int s = vram_of_[key];
    if (s < 0 || !vram_done(s)) return nullptr;
    vlru_.stamp[s] = step_;
    return res_ptr(s);
}

bool Store::promote(int key) {
    int s = vram_of_[key];
    if (s >= 0) {
        vlru_.stamp[s] = step_;
        vlru_.touch(s);
        return true;
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        s = vlru_.pick(step_, vbusy_, [&](int k) { return heat_[k]; });
    }
    if (s < 0) throw std::runtime_error("expert store: every resident VRAM slot is in use");
    const int old = vlru_.owner[s];
    if (old >= 0 && (heat_[key] < 2 * gain_ || heat_[key] <= margin_ * heat_[old])) return false;
    vlru_.touch(s);
    if (vlru_.owner[s] >= 0) demote(vlru_.owner[s], s);
    vlru_.owner[s] = key;
    vram_of_[key] = s;
    vlru_.stamp[s] = step_;
    vram_new(s);
    upload_when_read(ram_slot(key), res_ptr(s), &vready_[s], s);
    dry_ = false;
    return true;
}

const uint8_t* Store::bank(int key) {
    if (lent_) throw std::runtime_error("expert store: the bank is lent to the resident set (lend(false) first)");
    while (bank_next_ < nbank_ && vlru_.owner[nres_ + bank_next_] >= 0 && vlru_.stamp[nres_ + bank_next_] == step_)
        ++bank_next_;
    if (bank_next_ >= nbank_) throw std::runtime_error("expert store: more experts in a step than bank slots");
    const int s = nres_ + bank_next_++;
    if (!taken_[s - nres_]) {
        taken_[s - nres_] = 1;
        if (vlru_.owner[s] >= 0) {
            held_.push_back({s, vlru_.owner[s]});
            demote(vlru_.owner[s], s);
            vlru_.owner[s] = -1;
        }
        vram_new(s);
    }
    uint8_t* dst = res_ptr(s);
    if (ram_of_[key] >= 0) ++stats_.bank_ram;
    upload_when_read(ram_slot(key, true), dst, nullptr, -1);
    return dst;
}

void Store::demote(int key, int s) {
    vram_of_[key] = -1;
    if (ram_of_[key] >= 0) return;
    int r = alloc_ram(key, false);
    copying_[r] = 1;
    ++stats_.demotions;
    ck(cudaMemcpyAsync(ram_ptr(r), res_ptr(s), slot_, cudaMemcpyDeviceToHost, copy_), "demote");
    ck(cudaEventRecord(rev_[r], copy_), "event");
    {
        std::lock_guard<std::mutex> g(mu_);
        ++pending_;
    }
    auto* arg = new std::pair<Store*, int>(this, r);
    ck(cudaLaunchHostFunc(copy_, &Store::demoted, arg), "demote");
}

void CUDART_CB Store::demoted(void* p) {
    auto* a = static_cast<std::pair<Store*, int>*>(p);
    Store* st = a->first;
    {
        std::lock_guard<std::mutex> g(st->mu_);
        st->rready_[a->second].store(true, std::memory_order_release);
        --st->rbusy_[a->second];
        --st->pending_;
    }
    st->done_.notify_all();
    delete a;
}

bool Store::add_chunk(int c) {
    uint8_t* p = pinned_chunk();
    if (p == nullptr) return false;
    chunks_[c] = p;
    int r0 = c * per_chunk_, r1 = std::min(nram_, r0 + per_chunk_);
    std::lock_guard<std::mutex> g(mu_);
    for (int r = r0; r < r1; ++r) {
        rlru_.owner[r] = -1;
        rlru_.stamp[r] = 0;
        rready_[r].store(false, std::memory_order_relaxed);
        rbusy_[r] = 0;
        rlru_.order.splice(rlru_.order.begin(), rlru_.order, rlru_.pos[r]);
        free_ram_.push_back(r);
    }
    live_ += r1 - r0;
    return true;
}

bool Store::drop_chunk(int c) {
    int r0 = c * per_chunk_, r1 = std::min(nram_, r0 + per_chunk_);
    {
        std::lock_guard<std::mutex> g(mu_);
        for (int r = r0; r < r1; ++r)
            if (rbusy_[r] > 0) return false;
        for (int r = r0; r < r1; ++r) rbusy_[r] = -1;
        free_ram_.erase(std::remove_if(free_ram_.begin(), free_ram_.end(), [&](int r) { return r >= r0 && r < r1; }),
                        free_ram_.end());
    }
    for (int r = r0; r < r1; ++r) ck(cudaEventSynchronize(rev_[r]), "RAM slot");
    {
        std::lock_guard<std::mutex> g(mu_);
        for (int r = r0; r < r1; ++r) {
            if (rlru_.owner[r] >= 0) ram_of_[rlru_.owner[r]] = -1, lost_[rlru_.owner[r]] = uint8_t(Lost::given_back);
            rlru_.owner[r] = -1;
            if (r < int(cold_.size()) && cold_[r]) cold_[r] = 0, --ncold_;
            rlru_.order.splice(rlru_.order.end(), rlru_.order, rlru_.pos[r]);
        }
    }
    free_chunk(chunks_[c]);
    chunks_[c] = nullptr;
    live_ -= r1 - r0;
    stats_.ram_given_back += r1 - r0;
    return true;
}

bool Store::keep_ram(int64_t keep_mib, bool grow) {
    const int64_t chunk_mib = int64_t(kChunk >> 20);
    int64_t avail = meminfo_mib("MemAvailable");
    if (avail < 0) return false;
    const auto now = std::chrono::steady_clock::now();
    if (memory_stall() >= kStallPct) {
        keep_mib = std::max(keep_mib, avail + chunk_mib);
        calm_until_ = now + std::chrono::seconds(300);
    }
    while (avail < keep_mib) {
        int c = int(chunks_.size()) - 1;
        while (c >= 0 && chunks_[c] == nullptr) --c;
        if (c < 0 || live_ - (std::min(nram_, (c + 1) * per_chunk_) - c * per_chunk_) < 3 * NE) return false;
        if (!drop_chunk(c)) return false;
        avail = meminfo_mib("MemAvailable");
    }
    if (!grow || now < calm_until_ || avail < keep_mib + 2 * chunk_mib) return false;
    for (size_t c = 0; c < chunks_.size(); ++c)
        if (chunks_[c] == nullptr) return add_chunk(int(c));
    return false;
}

void Store::fence(cudaStream_t st) {
    cudaEvent_t e;
    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    ck(cudaEventRecord(e, copy_), "event");
    ck(cudaStreamWaitEvent(st, e, 0), "wait");
    cudaEventDestroy(e);
}

void Store::wait(cudaStream_t st) {
    {
        std::unique_lock<std::mutex> g(mu_);
        done_.wait(g, [&] { return pending_up_ == 0 || !error_.empty(); });
        if (!error_.empty()) throw std::runtime_error("expert loads: " + error_);
    }
    fence(st);
}

void Store::work() {
    for (;;) {
        Read j;
        {
            std::unique_lock<std::mutex> g(mu_);
            cv_.wait(g, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            j = queue_.front();
            queue_.pop_front();
        }
        uint8_t* down = ram_base(j.ram) + src_[j.key][0].off % kPage + DOWN;
        if (j.regroup) {
            group_down_part(staged_[j.ram], down, j.piece * DG / j.pieces, (j.piece + 1) * DG / j.pieces);
            {
                std::lock_guard<std::mutex> g(mu_);
                if (--left_[j.ram] > 0) continue;
                stages_free_.push_back(staged_[j.ram]);
                staged_[j.ram] = nullptr;
            }
            read_done(j, true);
            continue;
        }
        std::string err;
        try {
            read_piece(j);
        } catch (const std::exception& x) {
            err = x.what();
        }
        bool ok;
        {
            std::lock_guard<std::mutex> g(mu_);
            if (!err.empty()) {
                failed_[j.ram] = 1;
                if (error_.empty()) error_ = err;
            }
            if (--left_[j.ram] > 0) continue;
            ok = !failed_[j.ram];
        }
        if (ok && grouped_src_) {
            read_done(j, true);
            continue;
        }
        if (ok && j.pieces > 1) {
            uint8_t* st;
            {
                std::lock_guard<std::mutex> g(mu_);
                if (stages_free_.empty())
                    stages_.push_back(std::make_unique<uint8_t[]>(DOWNB)), stages_free_.push_back(stages_.back().get());
                st = stages_free_.back();
                stages_free_.pop_back();
            }
            std::memcpy(st, down, DOWNB);
            {
                std::lock_guard<std::mutex> g(mu_);
                staged_[j.ram] = st;
                left_[j.ram] = GPARTS;
                for (int p = GPARTS - 1; p >= 0; --p) queue_.push_front({j.key, j.ram, p, GPARTS, true});
            }
            cv_.notify_all();
            continue;
        }
        if (ok) group_down_host(down);
        read_done(j, ok);
    }
}

void Store::read_done(const Read& j, bool ok) {
    std::vector<Up> ups;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (ok) rready_[j.ram].store(true, std::memory_order_release);
        ups.swap(waiting_[j.ram]);
    }
    try {
        if (ok)
            for (const Up& u : ups) upload(j.ram, u.dst, u.flag, u.vslot);
    } catch (const std::exception& x) {
        std::lock_guard<std::mutex> g(mu_);
        if (error_.empty()) error_ = x.what();
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        rbusy_[j.ram] -= 1 + int(ups.size());
        for (const Up& u : ups)
            if (u.vslot >= 0) --vbusy_[u.vslot];
        pending_ -= 1 + int(ups.size());
        pending_up_ -= int(ups.size());
    }
    done_.notify_all();
}

// past the end of the file a read stops short, which is fine once the expert's own bytes are in
void Store::read_piece(const Read& j) {
    const Part& p = src_[j.key][0];
    const uint64_t a = p.off / kPage * kPage, e = (p.off + slot_ + kPage - 1) / kPage * kPage, need = p.off + slot_ - a;
    const uint64_t per = (need + j.pieces * kPage - 1) / (j.pieces * kPage) * kPage;
    const uint64_t lo = j.piece * per, hi = std::min(need, lo + per), end = j.piece + 1 == j.pieces ? e - a : lo + per;
    for (uint64_t done = lo; done < hi;) {
        ssize_t n = pread(p.fd, ram_base(j.ram) + done, end - done, off_t(a + done));
        if (n <= 0)
            throw std::runtime_error(std::string("reading an expert from the checkpoint failed: ") +
                                     (n < 0 ? std::strerror(errno) : "end of file"));
        done += uint64_t(n);
    }
}

}  // namespace m5
