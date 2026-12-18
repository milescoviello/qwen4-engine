// capi.cpp - see q4.h. Sampling: a row's distribution is the softmax of its top_k logits at the temperature, cut to the
// smallest prefix holding top_p; a draft d is kept with probability p(d) (the drafter proposes deterministically, so
// this is exact), a rejected row draws from p without d, and a fully kept window draws one more from its last row.
#include <sys/statvfs.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "df2.hpp"
#include "df2pack.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "lookup.hpp"
#include "q4.h"
#include "sample.hpp"

namespace {

using q4::Dist;
using q4::draw;
using q4::Rng;

constexpr int TOPN = 32, MAXS = 4, MAXROWS = 16, K = q4::Drafter::kDrafts, TOPK_DRAFT = 16;
// drafts are checked up to the first the selector gives less than DRAFT_CONF, and only while the chance that every
// draft so far is kept stays at least ROW_MIN (one session, more sessions): a verified row costs about half a
// millisecond (the experts it adds), more than an unlikely draft earns
constexpr float DRAFT_CONF = 0.4f;
constexpr double ROW_MIN[2] = {0.3, 0.4};
// a copy from the session's context (lookup.hpp) replaces the drafts when its earlier occurrence matches at least
// LOOKUP_MIN tokens back, it agrees with every draft the drafter is sure of (or the drafter gives its first less than
// LOOKUP_DOUBT) and it runs longer; at most MAXD drafts a session (Q4_DECODE_MAX tokens out), uncapped by ROW_MIN: a
// long copy is mostly kept whole
constexpr int LOOKUP_MIN = 8, MAXD = Q4_DECODE_MAX - 1;
constexpr float LOOKUP_DOUBT = 0.5f;

// a row's distribution from its top TOPN logits (largest first), under the loop guard with `guard`
Dist dist(const float* v, const int32_t* id, const q4_sampling& s, const std::vector<int32_t>* guard = nullptr,
          bool stuck = false) {
    const bool full = guard != nullptr && s.n_filler > 0 && q4::filler_full(*guard, s.filler, s.n_filler);
    return q4::top_dist(v, id, TOPN, s.temperature, s.top_k, s.top_p, s.min_p, guard, stuck ? s.think_end : -1,
                        full ? s.filler : nullptr, full ? s.n_filler : 0);
}

struct Session {
    int32_t pending = -1;
    bool seeded = false;
    Rng rng;
    std::map<int, std::pair<int32_t, size_t>> saved;  // checkpoint id -> its pending token and context length
    q4::Lookup look;                                  // the tokens the session has read
    double copy_rate = 0.9;                           // the rate a copied draft is kept
    size_t reply_from = 0;                            // where the reply began (the end of the last prompt read)
    bool reasoning = false;                           // the reply is in its reasoning, under the loop guard
    bool closed = false;                              // the guard ended this reply's reasoning, stuck in a loop
    void seed_once(const q4_sampling& s) {
        if (s.n_filler < 0 || s.n_filler > 8) throw std::runtime_error("q4_sampling: 0 to 8 filler tokens");
        if (s.n_stop < 0 || s.n_stop > 2) throw std::runtime_error("q4_sampling: 0 to 2 stop tokens");
        if (!seeded) rng.seed(s.seed), seeded = true;
    }
};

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
    q4::GgufFile f;
    q4::Engine e;
    std::unique_ptr<q4::Drafter> d;
    std::vector<Session> ses;
    std::vector<uint8_t> brk;  // the tokens that end a line or a sentence (the loop guard's stuck check)
    int max_ctx, ntap;

    static q4::EngineOptions opts(const q4_options& o) {
        q4::Df2Pack probe(o.drafter);
        q4::EngineOptions eo;
        eo.gguf = o.model;
        eo.slots = o.sessions;
        eo.max_ctx = o.max_ctx;
        eo.aux_ctx = o.aux_ctx;
        eo.aux_vram = o.aux_vram;
        eo.resizable = o.resizable != 0;
        // with a VRAM margin the K/V is sized after the drafter loads (fit_vram), up to the cells asked
        eo.vram_cells = o.vram_free_mib > 0 ? q4::Engine::kMinVramCells : o.vram_cells;
        for (int t : probe.cfg_ints("taps")) eo.taps.push_back(t + 1);  // a tap is the next layer's attention input
        return eo;
    }
    explicit q4_engine(const q4_options& o) : f(o.model), e(opts(o)), ses(o.sessions), max_ctx(o.max_ctx) {
        const auto tokens = f.meta().find("tokenizer.ggml.tokens");
        if (tokens == f.meta().end() || !std::holds_alternative<std::vector<std::string>>(tokens->second))
            throw std::runtime_error("q4_open: the model has no tokenizer.ggml.tokens");
        brk = q4::line_breaks(std::get<std::vector<std::string>>(tokens->second));
        const q4::DeviceTable emb = e.token_embedding();
        d = std::make_unique<q4::Drafter>(
            o.drafter, q4::DrafterTarget{emb.data, emb.type, emb.row_bytes, &f, o.draft_vocab}, o.sessions);
        // resizable: a session's drafter ring is allocated when it opens, in the VRAM the engine keeps for it
        if (o.resizable) {
            for (int s = 0; s < o.sessions; ++s) d->close(s);
            e.set_session_extra(d->session_bytes());
        }
        // plus what the first steps still allocate (their graphs and buffers: up to 330 MiB measured with four
        // sessions busy)
        if (o.vram_free_mib > 0)
            e.fit_vram((uint64_t)(o.vram_free_mib + 512) << 20,
                       o.vram_cells > 0 && o.vram_cells < o.max_ctx ? o.vram_cells : o.max_ctx);
        ntap = (int)opts(o).taps.size();
    }
    Session& at(int s) {
        if (s < 0 || s >= (int)ses.size()) throw std::runtime_error("q4: no such session");
        return ses[s];
    }
};

extern "C" {

q4_engine* q4_open(const q4_options* o, char* err, size_t len) {
    try {
        if (o == nullptr || o->model == nullptr || o->drafter == nullptr || o->draft_vocab == nullptr)
            throw std::runtime_error("q4_open: model, drafter and draft_vocab are needed");
        return new q4_engine(*o);
    } catch (const std::exception& x) {
        set_err(err, len, x.what());
        return nullptr;
    }
}
void q4_close(q4_engine* e) {
    delete e;
}
int q4_n_vocab(const q4_engine* e) {
    return e->e.n_vocab();
}
int q4_max_ctx(const q4_engine* e) {
    return e->max_ctx;
}
int q4_prompt_chunk(const q4_engine*) {
    return 512;
}
int q4_vram_cells(const q4_engine* e) {
    return e->e.vram_cells();
}
int q4_session_ctx(const q4_engine* e, int session, int* vram) {
    if (session < 0 || session >= (int)e->ses.size()) return -1;
    *vram = e->e.vram_cells(session);
    return e->e.session_ctx(session);
}
int64_t q4_cell_host_bytes(const q4_engine* e) {
    return (int64_t)e->e.cell_host_bytes();
}
int q4_expert_hits(const q4_engine* e, uint32_t* out, int cap) {
    try {
        const std::vector<uint32_t> h = e->e.expert_hits();
        std::copy(h.begin(), h.begin() + std::min<size_t>(h.size(), (size_t)std::max(cap, 0)), out);
        return (int)h.size();
    } catch (const std::exception&) {
        return -1;
    }
}
int q4_experts_per_layer(const q4_engine*) {
    return 256;
}
// this engine keeps every expert in VRAM
int q4_expert_tiers(const q4_engine* e, uint8_t* out, int cap) {
    try {
        const size_t n = e->e.expert_hits().size();
        std::fill_n(out, std::min<size_t>(n, (size_t)std::max(cap, 0)), uint8_t(0));
        return (int)n;
    } catch (const std::exception&) {
        return -1;
    }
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
int q4_loop_closed(const q4_engine* e, int session) {
    return session >= 0 && session < (int)e->ses.size() && e->ses[session].closed ? 1 : 0;
}
int64_t q4_disk_free(const char* path) {
    struct statvfs v{};
    if (path == nullptr || statvfs(path, &v) != 0) return -1;
    return (int64_t)v.f_bavail * (int64_t)v.f_frsize;
}
int q4_sessions(const q4_engine* e) {
    return (int)e->ses.size();
}
int q4_position(const q4_engine* e, int session) {
    return session >= 0 && session < (int)e->ses.size() ? e->e.pos(session) : -1;
}

int q4_feed(q4_engine* E, int session, const int32_t* tokens, int n, const q4_sampling* s, int32_t* next, char* err,
            size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        if (n < 1 || tokens == nullptr || s == nullptr || next == nullptr)
            throw std::runtime_error("q4_feed: tokens, a sampler and next are needed");
        se.seed_once(*s);
        for (int i = 0; i < n; ++i) se.look.push(tokens[i]);
        float v[MAXROWS * TOPN];
        int32_t id[MAXROWS * TOPN];
        // chunks a layer at a time, the rest in steps; the drafter's context 16 rows at a time
        for (int i = 0, T = 0; i < n; i += T) {
            const int p0 = E->e.pos(session), C = q4::Engine::chunk_size(n - i);
            if (C > 0) {
                T = C;
                E->e.prefill_chunk(session, tokens + i, C);
                for (int r = 0; r < C; r += MAXROWS)
                    E->d->context(E->e.chunk_taps() + (size_t)r * E->ntap * 2048, MAXROWS, p0 + r, E->e.stream(),
                                  session);
            } else {
                T = std::min(MAXROWS, n - i);
                const int32_t* tk[MAXS] = {};
                int Ts[MAXS] = {};
                tk[session] = tokens + i, Ts[session] = T;
                E->e.step_batch(tk, Ts, false);
                E->d->context(E->e.taps(), T, p0, E->e.stream(), session);
            }
            if (i + T == n) {
                const int last = std::min(T, MAXROWS) - 1;  // a chunk leaves its last 16 rows
                E->e.topn(v, id);
                se.pending = draw(dist(v + last * TOPN, id + last * TOPN, *s), se.rng);
            }
        }
        se.reply_from = se.look.size();
        se.reasoning = s->think_end >= 0;
        se.closed = false;
        *next = se.pending;
    });
}

int q4_decode(q4_engine* E, const int* sessions, int n, const q4_sampling* s, int32_t* out, int* nout, char* err,
              size_t len) {
    return guard(err, len, [&] {
        if (n < 1 || n > MAXS || sessions == nullptr || s == nullptr || out == nullptr || nout == nullptr)
            throw std::runtime_error("q4_decode: 1 to 4 sessions, samplers and outputs are needed");
        int slot[MAXS], anchor[MAXS], at[MAXS];
        for (int i = 0; i < n; ++i) {
            Session& se = E->at(sessions[i]);
            for (int j = 0; j < i; ++j)
                if (sessions[j] == sessions[i]) throw std::runtime_error("q4_decode: a session twice");
            if (se.pending < 0) throw std::runtime_error("q4_decode: the session has no pending token (q4_feed first)");
            se.seed_once(s[i]);
            slot[i] = sessions[i], anchor[i] = se.pending, at[i] = E->e.pos(sessions[i]);
        }
        // a sampling session's drafts are drawn from the drafter's distribution q (speculative sampling: each kept
        // with min(1, p / q), a rejection drawn from max(0, p - q)), so the output follows the target's sampling
        // exactly
        // a copy from each session's context, and the PLE rows of its window's first token and the copy requested
        // while the drafter runs
        int32_t cp[MAXS][MAXD];
        int kc[MAXS];
        for (int i = 0; i < n; ++i) {
            Session& se = E->ses[slot[i]];
            se.look.push(anchor[i]);
            kc[i] = se.look.drafts(LOOKUP_MIN, MAXD, cp[i]);
            int32_t w[MAXD + 1] = {anchor[i]};
            std::copy(cp[i], cp[i] + kc[i], w + 1);
            E->e.prefetch_rows(slot[i], w, kc[i] + 1);
        }
        q4::DraftSampling dsamp[MAXS];
        for (int i = 0; i < n; ++i)
            if (s[i].temperature > 0.0f)
                dsamp[i] = q4::DraftSampling{s[i].temperature, s[i].top_p, std::min(s[i].top_k, TOPK_DRAFT),
                                             (uint32_t)E->ses[slot[i]].rng.next()};
        E->d->draft_batch(slot, anchor, at, n, dsamp);
        // each session's drafts within DRAFT_CONF and ROW_MIN, or a copy from its context; past the step's rows, the
        // likeliest kept first
        int32_t dr[MAXS][MAXD];
        float pr[MAXS][MAXD];
        q4::DraftQ dq[MAXS];
        int want[MAXS] = {}, k[MAXS] = {};
        bool copied[MAXS] = {};
        double kept[MAXS];
        for (int i = 0; i < n; ++i) {
            Session& se = E->ses[slot[i]];
            const bool sampled = s[i].temperature > 0.0f;
            E->d->read(dr[i], pr[i], slot[i], sampled ? &dq[i] : nullptr);
            const auto sure = [&](const float* p) {
                int w = 0;
                for (double c = 1.0; w < K && p[w] >= DRAFT_CONF && c * p[w] >= ROW_MIN[n > 1];) c *= p[w++];
                return w;
            };
            want[i] = sure(pr[i]);
            // the copy is checked against the greedy walk: a choice made on drawn drafts would bias the ones left
            const int32_t* gd = sampled ? dq[i].best : dr[i];
            const float* gp = sampled ? dq[i].best_p : pr[i];
            const int gw = sampled ? sure(gp) : want[i];
            int agree = 0;
            while (agree < std::min(gw, kc[i]) && cp[i][agree] == gd[agree]) ++agree;
            if (kc[i] > gw && ((gw > 0 && agree == gw) || gp[0] < LOOKUP_DOUBT)) {
                std::copy(cp[i], cp[i] + kc[i], dr[i]);
                std::fill(pr[i], pr[i] + kc[i], (float)se.copy_rate);
                want[i] = kc[i], copied[i] = true;
            }
            kept[i] = 1.0;
        }
        for (int budget = MAXROWS - n; budget > 0; --budget) {
            int best = -1;
            for (int i = 0; i < n; ++i)
                if (k[i] < want[i] && (best < 0 || kept[i] * pr[i][k[i]] > kept[best] * pr[best][k[best]])) best = i;
            if (best < 0) break;
            kept[best] *= pr[best][k[best]];
            ++k[best];
        }
        int32_t win[MAXS][MAXD + 1];
        const int32_t* tk[MAXS] = {};
        int Ts[MAXS] = {}, r0[MAXS] = {};
        for (int i = 0; i < n; ++i) {
            win[i][0] = anchor[i];
            std::copy(dr[i], dr[i] + k[i], win[i] + 1);
            tk[slot[i]] = win[i], Ts[slot[i]] = k[i] + 1;
        }
        for (int sl = 0, r = 0; sl < MAXS; ++sl) r0[sl] = r, r += Ts[sl];
        E->e.step_batch(tk, Ts, true);
        float v[MAXROWS * TOPN];
        int32_t id[MAXROWS * TOPN];
        E->e.topn(v, id);
        int acc[MAXS] = {};
        for (int i = 0; i < n; ++i) {
            Session& se = E->ses[slot[i]];
            const int base = r0[slot[i]];
            int m = 0;
            int32_t nt = -1;
            const bool sampled = s[i].temperature > 0.0f && !copied[i];
            // row m's distribution, under the loop guard while the reply reasons (its reasoning so far, up to
            // kLoopWindow tokens, and the drafts kept before row m)
            std::vector<int32_t> tx;
            if (se.reasoning) tx = q4::loop_text(se.look.tokens(), se.reply_from, s[i].think_begin, s[i].think_end);
            const auto row = [&](int r) {
                const bool stuck = se.reasoning && s[i].think_end >= 0 && q4::loop_stuck(tx, E->brk);
                se.closed = se.closed || stuck;
                return dist(v + (base + r) * TOPN, id + (base + r) * TOPN, s[i], se.reasoning ? &tx : nullptr, stuck);
            };
            for (; m < k[i] && nt < 0; ++m) {
                const Dist pd = row(m);
                nt = sampled ? q4::verify_drawn(pd, dq[i].tok[m], dq[i].q[m], TOPK_DRAFT, dr[i][m], dq[i].of[m], se.rng)
                             : q4::verify_fixed(pd, dr[i][m], se.rng);
                // a kept draft that ends the reply is its pending token, as if drawn there: nothing after it is read
                if (nt < 0 && std::find(s[i].stop, s[i].stop + s[i].n_stop, dr[i][m]) != s[i].stop + s[i].n_stop)
                    nt = dr[i][m];
                if (nt < 0 && se.reasoning) tx.push_back(dr[i][m]);
            }
            if (nt >= 0) --m;
            if (nt < 0) nt = draw(row(m), se.rng);
            for (int j = 0; j <= m && se.reasoning; ++j) se.reasoning = (j < m ? dr[i][j] : nt) != s[i].think_end;
            for (int j = 0; j < m; ++j) out[i * Q4_DECODE_MAX + j] = dr[i][j];
            out[i * Q4_DECODE_MAX + m] = nt;
            nout[i] = m + 1;
            for (int j = 0; j < m; ++j) se.look.push(dr[i][j]);
            if (copied[i]) se.copy_rate = q4::Lookup::rate_after(se.copy_rate, m, k[i]);
            acc[slot[i]] = m + 1;
            E->d->context(E->e.taps() + (size_t)base * E->ntap * 2048, m + 1, at[i], E->e.stream(), slot[i]);
            se.pending = nt;
        }
        E->e.accept_batch(acc);
    });
}

int q4_save(q4_engine* E, int session, int id, char* err, size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        E->e.save(session, id);
        se.saved[id] = {se.pending, se.look.size()};
    });
}
int q4_restore(q4_engine* E, int session, int id, char* err, size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        const auto it = se.saved.find(id);
        if (it == se.saved.end()) throw std::runtime_error("q4_restore: no such checkpoint");
        E->e.restore(session, id);
        se.pending = it->second.first;
        se.look.truncate(it->second.second);
    });
}
int q4_copy(q4_engine* E, int src, int id, int dst, char* err, size_t len) {
    return guard(err, len, [&] {
        const Session& s = E->at(src);
        const auto it = s.saved.find(id);
        if (it == s.saved.end()) throw std::runtime_error("q4_copy: no such checkpoint");
        E->at(dst);
        E->e.copy_session(src, id, dst);
        Session d;
        d.pending = it->second.first;
        d.look = s.look;
        d.look.truncate(it->second.second);
        E->ses[dst] = std::move(d);
    });
}
int q4_park(q4_engine* E, int session, const int* ids, int n, const char* path, char* err, size_t len) {
    return guard(err, len, [&] {
        const Session& s = E->at(session);
        if (path == nullptr || ids == nullptr || n < 1) throw std::runtime_error("q4_park: checkpoints and a path");
        for (int i = 0; i < n; ++i)
            if (s.saved.find(ids[i]) == s.saved.end()) throw std::runtime_error("q4_park: no such checkpoint");
        E->e.park(session, std::vector<int>(ids, ids + n), path);
    });
}
int q4_unpark(q4_engine* E, int session, const char* path, int upto, const int* ids, int n, int* position, char* err,
              size_t len) {
    return guard(err, len, [&] {
        E->at(session);
        if (path == nullptr || position == nullptr || n < 0 || (n > 0 && ids == nullptr))
            throw std::runtime_error("q4_unpark: a path, position and n ids are needed");
        const std::vector<int> want(ids, ids + n);
        const std::vector<int32_t> t = E->e.unpark(session, want, path, upto);
        Session d;
        for (int32_t x : t) d.look.push(x);
        for (int id : want)
            if (const int p = E->e.checkpoint_position(session, id); id >= 0 && p >= 0) d.saved[id] = {-1, (size_t)p};
        E->ses[session] = std::move(d);
        *position = (int)t.size();
    });
}
int q4_layout(q4_engine* E, const int* cells, const int* hot, char* err, size_t len) {
    return guard(err, len, [&] {
        bool h[MAXS] = {};
        for (size_t i = 0; i < E->ses.size(); ++i) {
            h[i] = hot[i] != 0;
            if (cells[i] == 0) E->d->close((int)i);
        }
        E->e.layout(cells, h);
        for (size_t i = 0; i < E->ses.size(); ++i)
            if (cells[i] == 0)
                E->ses[i] = Session{};
            else
                E->d->open((int)i);
    });
}
int q4_reset(q4_engine* E, int session, char* err, size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        E->e.reset(session);
        se = Session{};
    });
}
int q4_wait(q4_engine* E, char* err, size_t len) {
    return guard(err, len, [&] {
        if (cudaStreamSynchronize(E->e.stream()) != cudaSuccess) throw std::runtime_error("q4_wait: the stream failed");
    });
}
int q4_has_vision(const q4_engine*) {
    return 0;
}
int q4_image(q4_engine*, int, const float*, int, int, int, char* err, size_t len) {
    set_err(err, len, "Qwen4: no vision encoder in this engine yet");
    return -1;
}

}  // extern "C"
