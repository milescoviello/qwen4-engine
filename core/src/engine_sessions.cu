#include "engine_impl.cuh"

namespace q4 {

void Engine::fit_vram(uint64_t keep_free, int up_to) {
    Impl& I = *p_;
    for (const auto& se : I.ses)
        if (se.reached > 0) throw std::runtime_error("engine: fit_vram before the first step");
    ck(cudaFree(I.smem), "free");
    I.smem = nullptr;
    size_t fr = 0, total = 0;
    ck(cudaMemGetInfo(&fr, &total), "memory");
    const uint64_t keep = keep_free + (2u << 20);  // and the allocation's last page
    I.budget = fr > keep ? fr - keep : 0;
    I.keep_free_mib = (int)(keep_free >> 20);
    I.vram_most = up_to;
    I.place(I.rings(I.caps, std::vector<char>(I.opt.slots, 1)));
}

void Engine::set_session_extra(uint64_t bytes) {
    p_->session_extra = bytes;
}

void Engine::layout(const int* cells, const bool* hot) {
    Impl& I = *p_;
    const int n = I.opt.slots;
    if (!I.resizable) throw std::runtime_error("engine: layout() needs a resizable engine");
    if (I.budget == 0) throw std::runtime_error("engine: fit_vram before layout()");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a layout");
    std::vector<int> c(cells, cells + n);
    std::vector<char> h(hot, hot + n);
    for (int sl = 0; sl < n; ++sl)
        if (c[sl] < 0 || c[sl] > I.opt.max_ctx || (c[sl] > 0 && I.ses[sl].position > c[sl]))
            throw std::runtime_error("engine: a session's size is 0 to max_ctx cells and holds what it read");
    const std::vector<int> ring = I.rings(c, h);  // before anything changes: it may find no room
    ck(cudaDeviceSynchronize(), "layout");
    const size_t nl = I.qsa_layers();
    std::vector<std::vector<uint8_t>> pooled(n);
    for (int sl = 0; sl < n; ++sl) {
        const int pos = I.ses[sl].position;
        if (c[sl] == 0 || I.caps[sl] == 0 || pos == 0) continue;
        const size_t g = (size_t)(pos / IGROUP + 1) * ID;
        pooled[sl].resize(nl * g);
        size_t k = 0;
        for (size_t il = 0; il < I.L.size(); ++il)
            if (!I.L[il].recr)
                ck(cudaMemcpy(pooled[sl].data() + g * k++, I.qs[il].pooled[sl], g, cudaMemcpyDeviceToHost), "layout");
    }
    for (int sl = 0; sl < n; ++sl) {
        if (c[sl] == 0 && I.caps[sl] > 0) reset(sl);
        // the ring holds nothing past the position: a checkpoint further on would miss its cells
        for (auto it = I.ckpt.begin(); it != I.ckpt.end();)
            if (it->first.first == sl && it->second.position > I.ses[sl].position) {
                I.spare_ckpt.push_back(it->second.buf);
                it = I.ckpt.erase(it);
            } else {
                ++it;
            }
        I.ses[sl].reached = I.ses[sl].position;
    }
    ck(cudaFree(I.smem), "free");
    I.smem = nullptr;
    I.drop_graphs();
    for (int sl = 0; sl < n; ++sl)
        if (c[sl] == 0 && I.state_mem[sl] != nullptr) {
            ck(cudaFree(I.state_mem[sl]), "free");
            I.state_place(sl, nullptr);
        } else if (c[sl] > 0 && I.state_mem[sl] == nullptr) {
            I.state_place(sl, dalloc<float>(I.state_floats()));
        }
    I.caps = c;
    I.place(ring);
    for (int sl = 0; sl < n; ++sl) {
        const int pos = I.ses[sl].position;
        const size_t g = (size_t)(pos / IGROUP + 1) * ID;
        size_t k = 0;
        for (size_t il = 0; il < I.L.size() && !pooled[sl].empty(); ++il) {
            if (I.L[il].recr) continue;
            ck(cudaMemcpy(I.qs[il].pooled[sl], pooled[sl].data() + g * k++, g, cudaMemcpyHostToDevice), "layout");
            const KvCache& kv = I.qs[il].kv[sl];
            for (auto [d, hp] : {std::pair{kv.k, kv.hk}, std::pair{kv.v, kv.hv}})
                I.copy_cells(d, kv.ring, hp, 0, std::max(0, pos - (kv.ring - MAXT)), pos, I.st);
        }
        I.host_free(sl, c[sl]);
    }
}

void Engine::save(int slot, int id) {
    Impl& I = *p_;
    if (slot < 0 || slot >= I.slots) throw std::runtime_error("engine: no such session");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a checkpoint");
    Impl::Checkpoint& c = I.ckpt[{slot, id}];
    if (c.buf == nullptr && !I.spare_ckpt.empty()) {
        c.buf = I.spare_ckpt.back();
        I.spare_ckpt.pop_back();
    } else if (c.buf == nullptr) {
        ck(cudaMallocHost(&c.buf, I.ckpt_floats(slot) * sizeof(float)), "checkpoint");
    }
    I.copy_state(slot, c.buf, true);
    c.position = I.ses[slot].position;
    c.history = I.ses[slot].history;
    ck(cudaStreamSynchronize(I.st), "checkpoint");
}

void Engine::restore(int slot, int id) {
    Impl& I = *p_;
    const auto it = I.ckpt.find({slot, id});
    if (it == I.ckpt.end()) throw std::runtime_error("engine: no such checkpoint");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a restore");
    const Impl::Checkpoint& c = it->second;
    I.copy_state(slot, c.buf, false);
    for (const auto& q : I.qs) stage_cache_clear(q, slot, I.st);
    Impl::Session& se = I.ses[slot];
    // a VRAM ring slot of a cell the session reads again may hold a later cell (any written up to `reached`, the
    // furthest ever): those cells come back from the host copy, in at most two runs of slots
    for (auto& q : I.qs) {
        const KvCache& kv = q.kv[slot];
        if (kv.hk == nullptr) continue;
        const int lo = std::max(0, c.position - (kv.ring - MAXT)), hi = std::min(c.position, se.reached - kv.ring);
        for (auto [d, h] : {std::pair{kv.k, kv.hk}, std::pair{kv.v, kv.hv}})
            I.copy_cells(d, kv.ring, h, 0, lo, hi, I.st);
    }
    se.position = c.position;
    se.history = c.history;
    ck(cudaStreamSynchronize(I.st), "restore");
}

void Engine::copy_session(int src, int id, int dst) {
    Impl& I = *p_;
    if (src < 0 || src >= I.slots || dst < 0 || dst >= I.slots || src == dst)
        throw std::runtime_error("engine: copy_session takes two sessions");
    const auto it = I.ckpt.find({src, id});
    if (it == I.ckpt.end()) throw std::runtime_error("engine: no such checkpoint");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a copy");
    const Impl::Checkpoint& c = it->second;
    const int P = c.position;
    if (P > I.cap(dst) || P > I.ses[src].reached)
        throw std::runtime_error("engine: the checkpoint is past the session's cells");
    reset(dst);
    ck(cudaStreamSynchronize(I.st), "copy");
    I.copy_state(dst, c.buf, false);
    I.host_need(dst, P);
    for (auto& q : I.qs) {
        const KvCache &from = q.kv[src], &to = q.kv[dst];
        if (from.k == nullptr) continue;
        if (q.pooled[src] != nullptr)
            ck(cudaMemcpyAsync(q.pooled[dst], q.pooled[src], (size_t)(P / IGROUP + 1) * ID, cudaMemcpyDeviceToDevice,
                               I.st),
               "copy");
        // every cell is in the host copy, or (without one) in the ring at its own slot
        for (int isv = 0; isv < 2; ++isv) {
            const uint8_t* s = isv ? (from.hv != nullptr ? from.hv : from.v) : (from.hk != nullptr ? from.hk : from.k);
            uint8_t* d = isv ? (to.hv != nullptr ? to.hv : to.v) : (to.hk != nullptr ? to.hk : to.k);
            I.copy_cells(d, 0, s, 0, 0, P, I.st);
            if (to.hk == nullptr) continue;
            I.copy_cells(isv ? to.v : to.k, to.ring, d, 0, std::max(0, P - (to.ring - MAXT)), P, I.st);
        }
    }
    Impl::Session& se = I.ses[dst];
    se.position = se.reached = P;
    se.history = c.history;
    ck(cudaStreamSynchronize(I.st), "copy");
}

struct ParkHead {
    char magic[4];
    uint32_t version;
    uint64_t state_floats;
    uint32_t qsa_layers, kvrow;
    int32_t checkpoints, cells;
};
constexpr uint32_t kParkVersion = 1;
constexpr int kParkMax = 8;
namespace {
struct File {
    FILE* f;
    File(const std::string& path, const char* mode) : f(std::fopen(path.c_str(), mode)) {
        if (f == nullptr) throw std::runtime_error("engine: cannot open " + path);
    }
    ~File() {
        if (f != nullptr) std::fclose(f);
    }
    void put(const void* p, size_t n) {
        if (n > 0 && std::fwrite(p, 1, n, f) != n) throw std::runtime_error("engine: a parked session's file: write");
    }
    void get(void* p, size_t n) {
        if (n > 0 && std::fread(p, 1, n, f) != n) throw std::runtime_error("engine: a parked session's file: short");
    }
    void skip(size_t n) {
        if (n > 0 && std::fseek(f, (long)n, SEEK_CUR) != 0)
            throw std::runtime_error("engine: a parked session's file: short");
    }
};
}  // namespace

void Engine::park(int slot, const std::vector<int>& ids, const std::string& path) {
    Impl& I = *p_;
    if (ids.empty() || (int)ids.size() > kParkMax) throw std::runtime_error("engine: 1 to 8 checkpoints a park");
    std::vector<const Impl::Checkpoint*> cs;
    for (int id : ids) {
        const auto it = I.ckpt.find({slot, id});
        if (it == I.ckpt.end()) throw std::runtime_error("engine: no such checkpoint");
        cs.push_back(&it->second);
    }
    const Impl::Checkpoint* top =
        *std::max_element(cs.begin(), cs.end(), [](const auto* a, const auto* b) { return a->position < b->position; });
    const int P = top->position;
    if (P > I.ses[slot].reached) throw std::runtime_error("engine: the session went back before a checkpoint");
    ck(cudaStreamSynchronize(I.st), "park");
    const size_t rb = (size_t)AKV * qsa::KVROW, nf = I.ckpt_floats(slot);
    ParkHead h{{'Q', '4', 'P', 'K'}, kParkVersion,       nf, (uint32_t)I.qsa_layers(),
               (uint32_t)qsa::KVROW, (int32_t)cs.size(), P};
    File f(path, "wb");
    f.put(&h, sizeof h);
    for (const auto* c : cs) f.put(&c->position, sizeof c->position);
    f.put(top->history.data(), (size_t)P * sizeof(int32_t));
    for (const auto* c : cs) f.put(c->buf, nf * sizeof(float));
    std::vector<uint8_t> tmp;
    auto from_device = [&](const uint8_t* d, size_t n) {
        tmp.resize(n);
        ck(cudaMemcpy(tmp.data(), d, n, cudaMemcpyDeviceToHost), "park");
        f.put(tmp.data(), n);
    };
    for (size_t il = 0; il < I.L.size(); ++il) {
        if (I.L[il].recr) continue;
        const QsaSessions& q = I.qs[il];
        const KvCache& kv = q.kv[slot];
        if (kv.k == nullptr || q.pooled[slot] == nullptr) throw std::runtime_error("engine: the session is closed");
        from_device(q.pooled[slot], (size_t)(P / IGROUP + 1) * ID);
        // every cell is in the host copy, or (without one) in the ring at its own slot
        for (int isv = 0; isv < 2; ++isv) {
            if (kv.hk != nullptr)
                f.put(isv ? kv.hv : kv.hk, (size_t)P * rb);
            else
                from_device(isv ? kv.v : kv.k, (size_t)P * rb);
        }
    }
}

int Engine::checkpoint_position(int slot, int id) const {
    const auto it = p_->ckpt.find({slot, id});
    return it == p_->ckpt.end() ? -1 : it->second.position;
}

std::vector<int32_t> Engine::unpark(int slot, const std::vector<int>& ids, const std::string& path, int upto) {
    Impl& I = *p_;
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before an unpark");
    File f(path, "rb");
    ParkHead h{};
    f.get(&h, sizeof h);
    const size_t rb = (size_t)AKV * qsa::KVROW, nf = I.ckpt_floats(slot);
    if (std::memcmp(h.magic, "Q4PK", 4) != 0 || h.version != kParkVersion || h.state_floats != nf ||
        h.qsa_layers != I.qsa_layers() || h.kvrow != (uint32_t)qsa::KVROW || h.checkpoints < 1 ||
        h.checkpoints > kParkMax || h.cells < 0)
        throw std::runtime_error("engine: " + path + " is not a session parked by this model");
    if (!ids.empty() && (int)ids.size() != h.checkpoints)
        throw std::runtime_error("engine: " + path + " holds " + std::to_string(h.checkpoints) + " checkpoints");
    for (const auto& q : I.qs) stage_cache_clear(q, slot, I.st);
    int pos[kParkMax];
    f.get(pos, (size_t)h.checkpoints * sizeof(int));
    int k = -1;
    for (int i = 0; i < h.checkpoints; ++i)
        if (pos[i] <= std::min(upto, h.cells) && (k < 0 || pos[i] > pos[k])) k = i;
    if (k < 0) throw std::runtime_error("engine: no checkpoint of " + path + " to that position");
    const int P = pos[k], C = h.cells;
    if (P > I.cap(slot)) throw std::runtime_error("engine: a parked session past the session's cells");
    reset(slot);
    ck(cudaStreamSynchronize(I.st), "unpark");
    std::vector<int32_t> tokens(P);
    f.get(tokens.data(), (size_t)P * sizeof(int32_t));
    f.skip((size_t)(C - P) * sizeof(int32_t));
    std::vector<float> st(nf);
    for (int i = 0; i < h.checkpoints; ++i) {
        const bool keep = !ids.empty() && ids[i] >= 0 && pos[i] <= P;
        if (i != k && !keep) {
            f.skip(nf * sizeof(float));
            continue;
        }
        f.get(st.data(), nf * sizeof(float));
        if (i == k) {
            I.copy_state(slot, st.data(), false);
            ck(cudaStreamSynchronize(I.st), "unpark");
        }
        if (keep) {
            Impl::Checkpoint& c = I.ckpt[{slot, ids[i]}];
            if (c.buf == nullptr && !I.spare_ckpt.empty()) {
                c.buf = I.spare_ckpt.back();
                I.spare_ckpt.pop_back();
            } else if (c.buf == nullptr) {
                ck(cudaMallocHost(&c.buf, nf * sizeof(float)), "checkpoint");
            }
            std::memcpy(c.buf, st.data(), nf * sizeof(float));
            c.position = pos[i];
            c.history.assign(tokens.begin(), tokens.begin() + pos[i]);
        }
    }
    I.host_need(slot, P);
    std::vector<uint8_t> tmp;
    for (size_t il = 0; il < I.L.size(); ++il) {
        if (I.L[il].recr) continue;
        const QsaSessions& q = I.qs[il];
        const KvCache& kv = q.kv[slot];
        if (kv.k == nullptr || q.pooled[slot] == nullptr) throw std::runtime_error("engine: the session is closed");
        tmp.resize((size_t)(C / IGROUP + 1) * ID);
        f.get(tmp.data(), tmp.size());
        ck(cudaMemcpy(q.pooled[slot], tmp.data(), (size_t)(P / IGROUP + 1) * ID, cudaMemcpyHostToDevice), "unpark");
        for (int isv = 0; isv < 2; ++isv) {
            uint8_t* ring = isv ? kv.v : kv.k;
            if (kv.hk == nullptr) {
                tmp.resize((size_t)P * rb);
                f.get(tmp.data(), tmp.size());
                ck(cudaMemcpy(ring, tmp.data(), tmp.size(), cudaMemcpyHostToDevice), "unpark");
            } else {
                uint8_t* host = isv ? kv.hv : kv.hk;
                f.get(host, (size_t)P * rb);
                I.copy_cells(ring, kv.ring, host, 0, std::max(0, P - (kv.ring - MAXT)), P, I.st);
            }
            f.skip((size_t)(C - P) * rb);
        }
    }
    Impl::Session& se = I.ses[slot];
    se.position = se.reached = P;
    se.history = tokens;
    ck(cudaStreamSynchronize(I.st), "unpark");
    return tokens;
}

void Engine::reset() {
    for (int sl = 0; sl < p_->slots; ++sl) reset(sl);
}

void Engine::reset(int slot) {
    Impl& I = *p_;
    if (slot < 0 || slot >= I.slots) throw std::runtime_error("engine: no such session");
    if (I.state_mem[slot] != nullptr) {
        for (auto [p, n] : I.state_of(slot)) ck(cudaMemsetAsync(p, 0, n * sizeof(float), I.st), "reset");
        ck(cudaStreamSynchronize(I.st), "reset");
    }
    for (auto it = I.ckpt.begin(); it != I.ckpt.end();)
        if (it->first.first == slot) {
            I.spare_ckpt.push_back(it->second.buf);
            it = I.ckpt.erase(it);
        } else {
            ++it;
        }
    for (const auto& q : I.qs) stage_cache_clear(q, slot, I.st);
    ck(cudaStreamSynchronize(I.st), "reset");
    I.ses[slot] = Impl::Session{};
    I.mode = Recur::Step;
}

}  // namespace q4
