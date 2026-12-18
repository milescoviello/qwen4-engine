// capi.cpp - q4.h for Mistral 5 Nano: one session, no drafter; a checkpoint holds the recurrent state, the attention
// cells stay where they were written; a parked session is its checkpoints, tokens and cells in a file (park.cpp).
// Sampling as the Qwen engine's (sample.hpp) over the top TOPN logits.
#include <sys/statvfs.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "m5/engine.hpp"
#include "q4.h"
#include "sample.hpp"

namespace {

constexpr int TOPN = 32;

void set_err(char* err, size_t len, const char* what) {
    if (err != nullptr && len > 0) std::snprintf(err, len, "%s", what);
}

template <class F>
int guard(char* err, size_t len, F f) {
    try {
        f();
        return 0;
    } catch (const std::exception& x) {
        set_err(err, len, x.what());
        return -1;
    }
}

}  // namespace

struct q4_engine {
    std::unique_ptr<m5::Engine> e;
    bool profile = false;  // M5_PROFILE: each prompt read's time by kind of block, to stderr
    int ctx;
    int span;  // a forward pass's tokens: each pass reads every routed expert it uses once
    q4::Rng rng;
    bool seeded = false;
    int32_t pending = -1;
    std::map<int, int32_t> saved;
    std::vector<float> logits = std::vector<float>(m5::geo::V);
    std::vector<int32_t> order = std::vector<int32_t>(m5::geo::V);

    void check(int session) const {
        if (session != 0) throw std::runtime_error("Mistral 5: one session (session 0)");
    }
    void sampler(const q4_sampling& s) {
        if (s.think_end >= 0 || s.n_filler > 0)
            throw std::runtime_error("Mistral 5: the loop guard is not implemented (Q4_LOOP_GUARD=0)");
        if (!seeded) rng.seed(s.seed), seeded = true;
    }
    // the token drawn from the logits of the last token read
    int32_t draw(const q4_sampling& s) {
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + TOPN, order.end(), [&](int32_t a, int32_t b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
        float v[TOPN];
        for (int i = 0; i < TOPN; ++i) v[i] = logits[order[i]];
        return q4::draw(q4::top_dist(v, order.data(), TOPN, s.temperature, s.top_k, s.top_p, nullptr, -1, nullptr, 0),
                        rng);
    }
};

extern "C" {

q4_engine* q4_open(const q4_options* o, char* err, size_t len) {
    try {
        if (o == nullptr || o->model == nullptr) throw std::runtime_error("q4_open: a checkpoint directory is needed");
        if (o->drafter != nullptr || o->draft_vocab != nullptr) throw std::runtime_error("Mistral 5: no drafter pack");
        if (o->sessions != 1 || o->aux_ctx > 0 || o->resizable)
            throw std::runtime_error("Mistral 5: one session of a fixed size");
        m5::Options mo;
        mo.dir = o->model;
        mo.ctx = o->max_ctx;
        if (o->vram_free_mib > 0) mo.vram_keep_mib = o->vram_free_mib;
        // M5_HITS: the file of expert hit counts that warms the expert tiers at start and is kept up to date
        if (const char* h = std::getenv("M5_HITS")) mo.hits = h;
        if (const char* k = std::getenv("M5_RAM_KEEP_MIB")) mo.ram_keep_mib = std::atoll(k);
        // M5_PROFILE=1: every prompt read reports where its time went (the blocks synchronized, a little slower)
        const char* pf = std::getenv("M5_PROFILE");
        mo.profile = pf != nullptr && std::strcmp(pf, "0") != 0;
        auto* E = new q4_engine;
        E->ctx = o->max_ctx;
        E->profile = mo.profile;
        E->span = mo.span;
        try {
            E->e = std::make_unique<m5::Engine>(mo);
        } catch (...) {
            delete E;
            throw;
        }
        return E;
    } catch (const std::exception& x) {
        set_err(err, len, x.what());
        return nullptr;
    }
}
void q4_close(q4_engine* e) {
    delete e;
}
int q4_n_vocab(const q4_engine*) {
    return m5::geo::V;
}
int q4_max_ctx(const q4_engine* e) {
    return e->ctx;
}
int q4_prompt_chunk(const q4_engine* e) {
    return e->span;
}
int q4_vram_cells(const q4_engine* e) {
    return e->ctx;
}
int q4_session_ctx(const q4_engine* e, int session, int* vram) {
    if (session != 0) return -1;
    *vram = e->ctx;
    return e->ctx;
}
int64_t q4_cell_host_bytes(const q4_engine*) {
    return 0;
}
int q4_expert_hits(const q4_engine*, uint32_t*, int) {
    return 0;
}
int q4_vram_info(int* free_mib, int* total_mib) {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -1;
    *free_mib = (int)(f >> 20);
    *total_mib = (int)(t >> 20);
    return 0;
}
int64_t q4_disk_free(const char* path) {
    struct statvfs v{};
    if (path == nullptr || statvfs(path, &v) != 0) return -1;
    return (int64_t)v.f_bavail * (int64_t)v.f_frsize;
}
int q4_sessions(const q4_engine*) {
    return 1;
}
int q4_position(const q4_engine* e, int session) {
    return session == 0 ? e->e->position() : -1;
}
int q4_loop_closed(const q4_engine*, int) {
    return 0;
}

int q4_feed(q4_engine* E, int session, const int32_t* tokens, int n, const q4_sampling* s, int32_t* next, char* err,
            size_t len) {
    return guard(err, len, [&] {
        E->check(session);
        if (n < 1 || tokens == nullptr || s == nullptr || next == nullptr)
            throw std::runtime_error("q4_feed: tokens, a sampler and next are needed");
        E->sampler(*s);
        const m5::Stats a = E->e->stats();
        const m5::StoreStats sa = E->e->store_stats();
        const auto t0 = std::chrono::steady_clock::now();
        E->e->feed(tokens, n, E->logits.data());
        if (E->profile) {
            const m5::Stats& b = E->e->stats();
            const m5::StoreStats& sb = E->e->store_stats();
            std::fprintf(stderr,
                         "m5: read %d tokens in %.2f s: waiting for streamed experts %.2f s; GDP %.2f, attention %.2f, "
                         "MoE %.2f, dense %.2f s; %llu disk reads, %llu uploads\n",
                         n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                         b.t_bank - a.t_bank, b.t_gdp - a.t_gdp, b.t_attn - a.t_attn, b.t_moe - a.t_moe,
                         b.t_dense - a.t_dense, (unsigned long long)(sb.disk_reads - sa.disk_reads),
                         (unsigned long long)(sb.uploads - sa.uploads));
        }
        E->pending = E->draw(*s);
        *next = E->pending;
    });
}

int q4_decode(q4_engine* E, const int* sessions, int n, const q4_sampling* s, int32_t* out, int* nout, char* err,
              size_t len) {
    return guard(err, len, [&] {
        if (n != 1 || sessions == nullptr || s == nullptr || out == nullptr || nout == nullptr)
            throw std::runtime_error("q4_decode: Mistral 5 decodes one session");
        E->check(sessions[0]);
        if (E->pending < 0) throw std::runtime_error("q4_decode: the session has no pending token (q4_feed first)");
        E->sampler(s[0]);
        E->e->feed(&E->pending, 1, E->logits.data());
        E->pending = E->draw(s[0]);
        out[0] = E->pending;
        nout[0] = 1;
    });
}

int q4_save(q4_engine* E, int session, int id, char* err, size_t len) {
    return guard(err, len, [&] {
        E->check(session);
        E->e->save(id);
        E->saved[id] = E->pending;
    });
}
int q4_restore(q4_engine* E, int session, int id, char* err, size_t len) {
    return guard(err, len, [&] {
        E->check(session);
        auto it = E->saved.find(id);
        if (it == E->saved.end()) throw std::runtime_error("q4_restore: no such checkpoint");
        E->e->restore(id);
        E->pending = it->second;
    });
}
int q4_copy(q4_engine*, int, int, int, char* err, size_t len) {
    set_err(err, len, "Mistral 5: one session, nothing to copy");
    return -1;
}
int q4_park(q4_engine* E, int session, const int* ids, int n, const char* path, char* err, size_t len) {
    return guard(err, len, [&] {
        E->check(session);
        if (path == nullptr || ids == nullptr || n < 1 || n > 8)
            throw std::runtime_error("q4_park: 1 to 8 checkpoints");
        std::vector<int> want(ids, ids + n);
        std::vector<int32_t> pending;
        for (int id : want) {
            auto it = E->saved.find(id);
            if (it == E->saved.end()) throw std::runtime_error("q4_park: no such checkpoint");
            pending.push_back(it->second);
        }
        E->e->park(want, pending, path);
    });
}
int q4_unpark(q4_engine* E, int session, const char* path, int upto, const int* ids, int n, int* position, char* err,
              size_t len) {
    return guard(err, len, [&] {
        E->check(session);
        if (path == nullptr || position == nullptr || n < 0 || (n > 0 && ids == nullptr))
            throw std::runtime_error("q4_unpark: a path, position and n ids are needed");
        const std::vector<int> want(ids, ids + n);
        const m5::Engine::Unparked u = E->e->unpark(path, upto, want);
        E->saved.clear();
        for (int i = 0; i < n; ++i)
            if (want[i] >= 0 && E->e->has_checkpoint(want[i])) E->saved[want[i]] = u.pending[i];
        E->pending = u.pending[u.which];
        *position = u.position;
    });
}
int q4_layout(q4_engine*, const int*, const int*, char* err, size_t len) {
    set_err(err, len, "Mistral 5: sessions of a fixed size (Q4_TOTAL_CTX=0)");
    return -1;
}
int q4_reset(q4_engine* E, int session, char* err, size_t len) {
    return guard(err, len, [&] {
        E->check(session);
        E->e->reset();
        E->pending = -1;
        E->saved.clear();
    });
}
int q4_wait(q4_engine*, char*, size_t) {
    return 0;
}

}  // extern "C"
