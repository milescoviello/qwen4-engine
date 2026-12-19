// capi.cpp - q4.h for Muse Glimmer: one session, drafted by its DFlash2 drafter when a pack is given
// (q4_options.drafter); a checkpoint holds the windowed blocks' newest cells (the global blocks' stay where they were
// written); a parked session is its checkpoints, tokens and cells in a file (park.cpp). Sampling as the other engines'
// (sample.hpp) over the top TOPN logits.
#include <sys/statvfs.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "mg/engine.hpp"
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
    std::unique_ptr<mg::Engine> e;
    int ctx = 0, chunk = 0;
    q4::Rng rng;
    bool seeded = false;
    int32_t pending = -1;
    std::map<int, int32_t> saved;
    std::vector<float> logits = std::vector<float>(mg::geo::V);
    std::vector<int32_t> order = std::vector<int32_t>(mg::geo::V);
    std::vector<float> vlog;
    int drafts = 0;        // MG_DRAFT: the most drafts a round verifies (0: none)
    float draft_p = 0.0f;  // MG_DRAFT_P: the drafter's probability a draft needs (lower ones end the round's drafts)

    void check(int session) const {
        if (session != 0) throw std::runtime_error("Muse Glimmer: one session (session 0)");
    }
    void sampler(const q4_sampling& s) {
        if (s.think_end >= 0 || s.n_filler > 0)
            throw std::runtime_error("Muse Glimmer: the loop guard is not implemented (Q4_LOOP_GUARD=0)");
        if (!seeded) rng.seed(s.seed), seeded = true;
    }
    q4::Dist dist(const float* lg, const q4_sampling& s) {
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + TOPN, order.end(),
                          [&](int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        float v[TOPN];
        for (int i = 0; i < TOPN; ++i) v[i] = lg[order[i]];
        return q4::top_dist(v, order.data(), TOPN, s.temperature, s.top_k, s.top_p, nullptr, -1, nullptr, 0);
    }
    // a round with drafts: the drafter's tokens after the pending one while it is sure enough of each, read with it in
    // one pass; each kept with the model's own probability of it (else the token drawn in its place ends the round),
    // and after all of them one drawn: out gets the kept drafts and the new pending token, their count returned
    int drafted(const q4_sampling& s, int32_t* out) {
        int32_t t[mg::Drafter::kBlock] = {pending}, d[mg::Drafter::kDrafts];
        float p[mg::Drafter::kDrafts];
        e->draft(pending, d, p);
        int n = 0;
        while (n < drafts && p[n] >= draft_p) t[n + 1] = d[n], ++n;
        const int T = n + 1;
        vlog.resize(size_t(T) * mg::geo::V);
        e->verify(t, T, vlog.data());
        int kept = 1;
        int32_t next = -1;
        for (int i = 0; i + 1 < T && next < 0; ++i) {
            next = q4::verify_fixed(dist(vlog.data() + size_t(i) * mg::geo::V, s), t[i + 1], rng);
            if (next < 0) out[kept++ - 1] = t[i + 1];
        }
        if (next < 0) next = q4::draw(dist(vlog.data() + size_t(T - 1) * mg::geo::V, s), rng);
        e->accept(kept);
        out[kept - 1] = next;
        return kept;
    }
    int32_t draw(const q4_sampling& s) { return q4::draw(dist(logits.data(), s), rng); }
};

extern "C" {

q4_engine* q4_open(const q4_options* o, char* err, size_t len) {
    try {
        if (o == nullptr || o->model == nullptr) throw std::runtime_error("q4_open: the Muse Glimmer GGUF is needed");
        if (o->draft_vocab != nullptr)
            throw std::runtime_error("Muse Glimmer: the drafter scores every token (no draft vocabulary)");
        if (o->sessions != 1 || o->aux_ctx > 0 || o->resizable)
            throw std::runtime_error("Muse Glimmer: one session of a fixed size");
        mg::Options mo;
        mo.gguf = o->model;
        mo.ctx = o->max_ctx;
        if (o->vram_free_mib > 0) mo.vram_free_mib = o->vram_free_mib;
        // MG_CHUNK: tokens a prompt pass reads (2048)
        if (const char* c = std::getenv("MG_CHUNK")) mo.chunk = std::max(16, std::atoi(c) / 16 * 16);
        // MG_PROFILE=1: each prompt read's time by kind of op, to stderr
        const char* pf = std::getenv("MG_PROFILE");
        mo.profile = pf != nullptr && std::strcmp(pf, "0") != 0;
        if (o->drafter != nullptr) mo.drafter = o->drafter;
        // MG_ACT8=1: prompt matmuls on the int8 tensor cores (each activation int8, a scale per 32)
        if (const char* a = std::getenv("MG_ACT8")) mo.act8 = std::strcmp(a, "0") != 0;
        auto E = std::make_unique<q4_engine>();
        if (o->drafter != nullptr) E->drafts = mg::Drafter::kDrafts;
        // MG_DRAFT=N (0 to 15): the most drafts a round verifies; MG_DRAFT_P: the drafter's probability each needs
        if (const char* d = std::getenv("MG_DRAFT")) E->drafts = std::clamp(std::atoi(d), 0, mg::Drafter::kDrafts);
        if (const char* d = std::getenv("MG_DRAFT_P")) E->draft_p = float(std::atof(d));
        if (o->drafter == nullptr) E->drafts = 0;
        E->ctx = o->max_ctx;
        E->chunk = mo.chunk;
        E->e = std::make_unique<mg::Engine>(mo);
        return E.release();
    } catch (const std::exception& x) {
        set_err(err, len, x.what());
        return nullptr;
    }
}
void q4_close(q4_engine* e) {
    delete e;
}
int q4_n_vocab(const q4_engine*) {
    return mg::geo::V;
}
int q4_max_ctx(const q4_engine* e) {
    return e->ctx;
}
int q4_prompt_chunk(const q4_engine* e) {
    return e->chunk;
}
int q4_vram_cells(const q4_engine* e) {
    return e->e->vram_cells();
}
int q4_session_ctx(const q4_engine* e, int session, int* vram) {
    if (session != 0) return -1;
    *vram = e->e->vram_cells();
    return e->ctx;
}
int64_t q4_cell_host_bytes(const q4_engine* e) {
    return e->e->vram_cells() < e->ctx ? (int64_t)(mg::geo::NL / 4) * mg::geo::KVD * 2 * 2 : 0;
}
int q4_expert_hits(const q4_engine*, uint32_t*, int) {
    return 0;
}
int q4_experts_per_layer(const q4_engine*) {
    return 0;
}
int q4_expert_tiers(const q4_engine*, uint8_t*, int) {
    return 0;
}
int64_t q4_expert_bytes(const q4_engine*) {
    return -1;
}
int q4_expert_lookups(const q4_engine*, uint64_t*) {
    return -1;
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
        E->e->feed(tokens, n, E->logits.data());
        E->pending = E->draw(*s);
        *next = E->pending;
    });
}

int q4_decode(q4_engine* E, const int* sessions, int n, const q4_sampling* s, int32_t* out, int* nout, char* err,
              size_t len) {
    return guard(err, len, [&] {
        if (n != 1 || sessions == nullptr || s == nullptr || out == nullptr || nout == nullptr)
            throw std::runtime_error("q4_decode: Muse Glimmer decodes one session");
        E->check(sessions[0]);
        if (E->pending < 0) throw std::runtime_error("q4_decode: the session has no pending token (q4_feed first)");
        E->sampler(s[0]);
        if (E->drafts > 0 && E->e->position() + mg::Drafter::kBlock <= E->ctx) {
            nout[0] = E->drafted(s[0], out);
            E->pending = out[nout[0] - 1];
        } else {
            E->e->verify(&E->pending, 1, E->logits.data());
            E->e->accept(1);
            E->pending = E->draw(s[0]);
            out[0] = E->pending;
            nout[0] = 1;
        }
        E->e->note_decoded(nout[0]);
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
    set_err(err, len, "Muse Glimmer: one session, nothing to copy");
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
        const mg::Engine::Unparked u = E->e->unpark(path, upto, want);
        E->saved.clear();
        for (int i = 0; i < n; ++i)
            if (want[i] >= 0 && E->e->has_checkpoint(want[i])) E->saved[want[i]] = u.pending[i];
        E->pending = u.pending[u.which];
        *position = u.position;
    });
}
int q4_layout(q4_engine*, const int*, const int*, char* err, size_t len) {
    set_err(err, len, "Muse Glimmer: a session of a fixed size (Q4_TOTAL_CTX=0)");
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
