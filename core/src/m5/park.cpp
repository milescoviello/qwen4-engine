// park.cpp - a session's checkpoints to a file and back, for the server to park a conversation when another prompt
// needs the session or the server stops: the tokens to the furthest checkpoint, each checkpoint's recurrent state, and
// the attention cells to there (they are positional: every checkpoint's cells are a prefix of them), the MTP block's
// too when it is loaded.
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "engine.hpp"

namespace m5 {

using namespace geo;

namespace {

constexpr uint32_t kVersion = 2;

struct Head {
    char magic[4];
    uint32_t version, gdp_layers, attn_layers;  // attention layers whose cells follow (the MTP block's last)
    uint64_t state_floats;
    int32_t checkpoints, cells;
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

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
    void skip(size_t n) {
        if (std::fseek(f, long(n), SEEK_CUR) != 0) throw std::runtime_error("park: " + path + " is cut short");
    }
    void close() {
        if (std::fclose(f) != 0) throw std::runtime_error("park: writing " + path);
        f = nullptr;
    }
};

// a cache's rows [0, n) of each array: the keys, values and index keys, then their scales
template <class F>
void each_array(const AttnCache& c, int n, F f) {
    f(c.k, uint64_t(n) * AD);
    f(c.v, uint64_t(n) * AD);
    f(c.ik, uint64_t(n) * ID);
    f(c.ks, uint64_t(n) * 2 * 4);
    f(c.vs, uint64_t(n) * 2 * 4);
    f(c.iks, uint64_t(n) * 4);
}

}  // namespace

void Engine::park(const std::vector<int>& ids, const std::vector<int32_t>& pending, const std::string& path) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    if (ids.empty() || ids.size() != pending.size()) throw std::runtime_error("park: checkpoints and their tokens");
    std::vector<const Snap*> cs;
    int P = 0;
    for (int id : ids) {
        auto it = snaps_.find(id);
        if (it == snaps_.end()) throw std::runtime_error("park: no such checkpoint");
        cs.push_back(&it->second);
        P = std::max(P, it->second.pos);
    }
    if (P > int(hist_.size())) throw std::runtime_error("park: the session was read back before a checkpoint");
    ck(cudaStreamSynchronize(st_), "park");
    const uint64_t sb = gdp_.size() * GH * GK * GV, hb = gdp_.size() * 3 * GCONV;
    std::vector<const AttnCache*> caches;
    for (const AttnCache& c : cache_) caches.push_back(&c);
    if (o_.mtp) caches.push_back(&mtp_cache_);
    Head h{{'M', '5', 'P', 'K'}, kVersion, uint32_t(gdp_.size()), uint32_t(caches.size()), sb + hb,
           int32_t(ids.size()),  P};
    File f(path, "wb");
    f.put(&h, sizeof h);
    for (const Snap* c : cs) f.put(&c->pos, sizeof c->pos);
    f.put(pending.data(), pending.size() * 4);
    f.put(hist_.data(), uint64_t(P) * 4);
    for (const Snap* c : cs) {
        f.put(c->S, sb * 4);
        f.put(c->hist, hb * 4);
    }
    std::vector<uint8_t> tmp;
    for (const AttnCache* c : caches)
        each_array(*c, P, [&](const void* d, uint64_t n) {
            tmp.resize(n);
            ck(cudaMemcpy(tmp.data(), d, n, cudaMemcpyDeviceToHost), "park");
            f.put(tmp.data(), n);
        });
    f.close();
}

Engine::Unparked Engine::unpark(const std::string& path, int upto, const std::vector<int>& ids) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    File f(path, "rb");
    Head h{};
    f.get(&h, sizeof h);
    const uint64_t sb = gdp_.size() * GH * GK * GV, hb = gdp_.size() * 3 * GCONV;
    // the model's attention layers, and the MTP block's when it was loaded (read here only if it is)
    const bool with_mtp = h.attn_layers == cache_.size() + 1;
    if (std::memcmp(h.magic, "M5PK", 4) != 0 || h.version != kVersion || h.gdp_layers != gdp_.size() ||
        (h.attn_layers != cache_.size() && !with_mtp) || h.state_floats != sb + hb || h.checkpoints < 1 ||
        h.checkpoints > 64 || h.cells < 0)
        throw std::runtime_error("unpark: " + path + " is not a session parked by this model");
    if (!ids.empty() && int(ids.size()) != h.checkpoints)
        throw std::runtime_error("unpark: " + path + " holds " + std::to_string(h.checkpoints) + " checkpoints");
    std::vector<int32_t> pos(h.checkpoints), pend(h.checkpoints);
    f.get(pos.data(), pos.size() * 4);
    f.get(pend.data(), pend.size() * 4);
    int k = -1;  // the furthest checkpoint to upto
    for (int i = 0; i < h.checkpoints; ++i)
        if (pos[i] <= std::min(upto, h.cells) && (k < 0 || pos[i] > pos[k])) k = i;
    if (k < 0) throw std::runtime_error("unpark: no checkpoint of " + path + " to that position");
    const int P = pos[k];
    if (P > o_.ctx || h.cells > o_.ctx) throw std::runtime_error("unpark: a parked session past the session's cells");
    reset();
    if (h.cells > kv_cap_) kv_fit(h.cells);
    hist_.resize(h.cells);
    f.get(hist_.data(), uint64_t(h.cells) * 4);
    hist_.resize(P);
    for (int i = 0; i < h.checkpoints; ++i) {
        const bool keep = !ids.empty() && ids[i] >= 0 && pos[i] <= P;
        if (i != k && !keep) {
            f.skip((sb + hb) * 4);
            continue;
        }
        Snap s{pos[i], nullptr, nullptr};
        ck(cudaMallocHost(&s.S, sb * 4), "pinned");
        ck(cudaMallocHost(&s.hist, hb * 4), "pinned");
        f.get(s.S, sb * 4);
        f.get(s.hist, hb * 4);
        if (i == k) {
            ck(cudaMemcpyAsync(gdp_S_, s.S, sb * 4, cudaMemcpyHostToDevice, st_), "unpark");
            ck(cudaMemcpyAsync(gdp_hist_, s.hist, hb * 4, cudaMemcpyHostToDevice, st_), "unpark");
            ck(cudaStreamSynchronize(st_), "unpark");
        }
        if (keep)
            snaps_[ids[i]] = s;
        else
            cudaFreeHost(s.S), cudaFreeHost(s.hist);
    }
    std::vector<uint8_t> tmp;
    std::vector<const AttnCache*> caches;
    for (const AttnCache& c : cache_) caches.push_back(&c);
    if (with_mtp) caches.push_back(o_.mtp ? &mtp_cache_ : nullptr);
    for (const AttnCache* c : caches) {
        std::vector<std::pair<void*, uint64_t>> parts;
        each_array(c ? *c : cache_[0], h.cells,
                   [&](const void* d, uint64_t n) { parts.push_back({const_cast<void*>(d), n}); });
        for (auto [d, n] : parts) {
            tmp.resize(n);
            f.get(tmp.data(), n);
            if (c) ck(cudaMemcpy(d, tmp.data(), n, cudaMemcpyHostToDevice), "unpark");
        }
    }
    pos_ = P;
    return {P, k, pend};
}

uint64_t Engine::state_hash() {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    ck(cudaStreamSynchronize(st_), "state");
    uint64_t x = 1469598103934665603ull;
    auto mix = [&](const void* d, uint64_t n) {
        std::vector<uint8_t> t(n);
        ck(cudaMemcpy(t.data(), d, n, cudaMemcpyDeviceToHost), "state");
        for (uint8_t b : t) x = (x ^ b) * 1099511628211ull;
    };
    mix(gdp_S_, gdp_.size() * GH * GK * GV * 4);
    mix(gdp_hist_, gdp_.size() * 3 * GCONV * 4);
    for (const AttnCache& c : cache_) each_array(c, pos_, mix);
    if (o_.mtp) each_array(mtp_cache_, pos_, mix);
    for (int i = 0; i < pos_ && i < int(hist_.size()); ++i) x = (x ^ uint32_t(hist_[i])) * 1099511628211ull;
    return x;
}

}  // namespace m5
