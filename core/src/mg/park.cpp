// park.cpp - the session's checkpoints to a file and back (the server parks a conversation when the server stops or
// another prompt needs the session): the tokens to the furthest checkpoint, the global blocks' cells to there (every
// checkpoint's are a prefix of them), each checkpoint's windowed cells (its newest WIN positions), and with a drafter
// its context rings (version 2: a conversation taken up again drafts from its own context, not the last one's).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mg/engine.hpp"

namespace mg {

using namespace geo;

namespace {

constexpr uint32_t kVersion = 2;  // 1: no drafter rings (still read)
constexpr int kWindowed = NL - NL / 4;

struct Head {
    char magic[4];
    uint32_t version;
    int32_t checkpoints, cells;  // cells: the furthest checkpoint's position
};

struct File {
    FILE* f;
    std::string path;
    File(const std::string& p, const char* mode) : f(std::fopen(p.c_str(), mode)), path(p) {
        if (!f) throw std::runtime_error("park: cannot open " + p);
    }
    ~File() {
        if (f) std::fclose(f);
    }
    void put(const void* p, size_t n) {
        if (n && std::fwrite(p, 1, n, f) != n) throw std::runtime_error("park: writing " + path);
    }
    void get(void* p, size_t n) {
        if (n && std::fread(p, 1, n, f) != n) throw std::runtime_error("park: " + path + " is cut short");
    }
    void skip(uint64_t n) {
        if (std::fseek(f, long(n), SEEK_CUR) != 0) throw std::runtime_error("park: " + path + " is cut short");
    }
    void close() {
        if (std::fclose(f) != 0) throw std::runtime_error("park: writing " + path);
        f = nullptr;
    }
};

uint64_t window_halves(int pos) {
    return (uint64_t)std::min(pos, WIN) * KVD * 2 * kWindowed;
}

}  // namespace

void Engine::park(const std::vector<int>& ids, const std::vector<int32_t>& pending, const std::string& path) {
    if (ids.empty() || ids.size() != pending.size()) throw std::runtime_error("park: one pending token a checkpoint");
    int far = 0;
    for (int id : ids) {
        if (!snaps_.count(id)) throw std::runtime_error("park: no checkpoint " + std::to_string(id));
        far = std::max(far, snaps_.at(id).pos);
    }
    const std::vector<int32_t>* hist = nullptr;
    for (int id : ids)
        if (snaps_.at(id).pos == far) hist = &snaps_.at(id).hist;
    File f(path + ".tmp", "wb");
    Head h{{'M', 'G', 'P', 'K'}, kVersion, (int32_t)ids.size(), far};
    f.put(&h, sizeof h);
    f.put(hist->data(), (size_t)far * 4);
    std::vector<__half> k((size_t)std::max(far, 1) * KVD), v(k.size());
    for (int l = 0; l < NL; ++l) {
        if (!global(l)) continue;
        cells_to_host(l, 0, far, k.data(), v.data());
        sync_now();
        f.put(k.data(), (size_t)far * KVD * 2);
        f.put(v.data(), (size_t)far * KVD * 2);
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        const Snap& s = snaps_.at(ids[i]);
        const int32_t rec[2] = {s.pos, pending[i]};
        f.put(rec, sizeof rec);
        f.put(s.host, window_halves(s.pos) * 2);
    }
    // the drafter's rings as they are at pos_ (-1: no drafter)
    const int32_t ring_pos = dr_ ? pos_ : -1;
    f.put(&ring_pos, sizeof ring_pos);
    if (dr_) {
        std::vector<uint8_t> rings(dr_->session_bytes());
        dr_->save_rings(rings.data());
        f.put(rings.data(), rings.size());
    }
    f.close();
    if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0)
        throw std::runtime_error("park: cannot rename " + path);
}

Engine::Unparked Engine::unpark(const std::string& path, int upto, const std::vector<int>& ids) {
    File f(path, "rb");
    Head h{};
    f.get(&h, sizeof h);
    if (std::memcmp(h.magic, "MGPK", 4) != 0 || h.version < 1 || h.version > kVersion || h.checkpoints < 1 ||
        h.cells < 0)
        throw std::runtime_error("unpark: " + path + " is not a Muse Glimmer park file");
    if (!ids.empty() && (int)ids.size() != h.checkpoints)
        throw std::runtime_error("unpark: one id a checkpoint of the file");
    const int far = h.cells;
    std::vector<int32_t> toks(far);
    f.get(toks.data(), (size_t)far * 4);
    // the checkpoints' records sit after the global cells: read them first to pick where the session goes
    const long cells_at = std::ftell(f.f);
    const uint64_t cell_bytes = (uint64_t)far * KVD * 2 * 2 * (NL / 4);
    f.skip(cell_bytes);
    struct Rec {
        int32_t pos, pending;
        long at;
    };
    std::vector<Rec> recs(h.checkpoints);
    for (auto& r : recs) {
        int32_t rec[2];
        f.get(rec, sizeof rec);
        r.pos = rec[0], r.pending = rec[1], r.at = std::ftell(f.f);
        if (r.pos < 0 || r.pos > far) throw std::runtime_error("unpark: a checkpoint past the file's cells");
        f.skip(window_halves(r.pos) * 2);
    }
    int32_t ring_pos = -1;
    const long rings_at = std::ftell(f.f) + (long)sizeof ring_pos;
    if (h.version >= 2) f.get(&ring_pos, sizeof ring_pos);
    int which = -1;
    for (int i = 0; i < h.checkpoints; ++i)
        if (recs[i].pos <= upto && (which < 0 || recs[i].pos > recs[which].pos)) which = i;
    if (which < 0) throw std::runtime_error("unpark: no checkpoint at or before " + std::to_string(upto));
    const int pos = recs[which].pos;
    if (pos > o_.ctx) throw std::runtime_error("unpark: the conversation is longer than the session");
    reset();
    std::fseek(f.f, cells_at, SEEK_SET);
    std::vector<__half> k((size_t)std::max(far, 1) * KVD), v(k.size());
    for (int l = 0; l < NL; ++l) {
        if (!global(l)) continue;
        f.get(k.data(), (size_t)far * KVD * 2);
        f.get(v.data(), (size_t)far * KVD * 2);
        cells_from_host(l, 0, pos, k.data(), v.data());
        sync_now();
    }
    Unparked u;
    u.position = pos;
    u.which = which;
    for (int i = 0; i < h.checkpoints; ++i) {
        u.pending.push_back(recs[i].pending);
        const bool keep = i == which || (!ids.empty() && ids[i] >= 0 && recs[i].pos <= pos);
        if (!keep) continue;
        Snap s;
        s.pos = recs[i].pos;
        s.hist.assign(toks.begin(), toks.begin() + s.pos);
        const uint64_t n = window_halves(s.pos);
        if (n > 0) {
            if (cudaMallocHost(&s.host, n * 2) != cudaSuccess) throw std::runtime_error("unpark: pinned memory");
            std::fseek(f.f, recs[i].at, SEEK_SET);
            f.get(s.host, n * 2);
        }
        if (i == which) {
            snaps_[-1] = std::move(s);
            restore(-1);
            const Snap& w = snaps_.at(-1);
            if (!ids.empty() && ids[i] >= 0) {
                Snap c;
                c.pos = w.pos;
                c.hist = w.hist;
                if (n > 0) {
                    if (cudaMallocHost(&c.host, n * 2) != cudaSuccess)
                        throw std::runtime_error("unpark: pinned memory");
                    std::memcpy(c.host, w.host, n * 2);
                }
                snaps_[ids[i]] = std::move(c);
            }
            cudaFreeHost(snaps_.at(-1).host);
            snaps_.erase(-1);
        } else {
            snaps_[ids[i]] = std::move(s);
        }
    }
    // the drafter's rings back when they still hold every position a draft at pos reads
    if (dr_ && ring_pos >= pos && ring_pos - pos <= Drafter::kRing - Drafter::kWindow) {
        std::vector<uint8_t> rings(dr_->session_bytes());
        std::fseek(f.f, rings_at, SEEK_SET);
        f.get(rings.data(), rings.size());
        dr_->load_rings(rings.data());
    }
    return u;
}

}  // namespace mg
