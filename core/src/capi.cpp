// capi.cpp - see q4.h. Sampling: a row's distribution is the softmax of its top_k logits at the temperature, cut to the
// smallest prefix holding top_p; a draft d is kept with probability p(d) (the drafter proposes deterministically, so
// this is exact), a rejected row draws from p without d, and a fully kept window draws one more from its last row.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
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

// a row's distribution from its top TOPN logits (largest first)
Dist dist(const float* v, const int32_t* id, const q4_sampling& s) {
    Dist d;
    if (s.temperature <= 0.0f) {
        d.ids = {id[0]};
        d.p = {1.0};
        return d;
    }
    const int k = std::min(std::max(s.top_k, 1), TOPN);
    double z = 0.0;
    std::vector<double> e(k);
    for (int j = 0; j < k; ++j) z += e[j] = std::exp((double)(v[j] - v[0]) / s.temperature);
    double c = 0.0;
    for (int j = 0; j < k; ++j) {
        d.ids.push_back(id[j]);
        d.p.push_back(e[j] / z);
        c += e[j] / z;
        if (c >= s.top_p) break;
    }
    for (auto& p : d.p) p /= c;
    return d;
}

struct Session {
    int32_t pending = -1;
    bool seeded = false;
    Rng rng;
    std::map<int, std::pair<int32_t, size_t>> saved;  // checkpoint id -> its pending token and context length
    q4::Lookup look;                                  // the tokens the session has read
    double copy_rate = 0.9;                           // the rate a copied draft is kept
    void seed_once(const q4_sampling& s) {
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
    int max_ctx, ntap;
    int rounds = 0;  // decode rounds, for adapting the experts in VRAM

    static q4::EngineOptions opts(const q4_options& o) {
        q4::EngineOptions eo;
        eo.gguf = o.model;
        eo.slots = o.sessions;
        eo.max_ctx = o.max_ctx;
        // with a VRAM margin the K/V is sized after the drafter loads (fit_vram), up to the cells asked
        eo.vram_cells = o.vram_free_mib > 0 ? q4::Engine::kMinVramCells : o.vram_cells;
        eo.expert_vram_mib = o.expert_vram_mib;
        eo.count_experts = o.count_experts != 0;
        eo.prefill_chunks = std::max(1, o.prefill_chunks);
        eo.adapt_experts = o.adapt_experts != 0;
        eo.aux_ctx = o.aux_ctx;
        eo.cpu_experts = o.cpu_experts;
        eo.attn_tok = o.attn_tok;
        if (o.expert_profile != nullptr) eo.expert_profile = o.expert_profile;
        if (o.drafter != nullptr)
            for (int t : q4::Df2Pack(o.drafter).cfg_ints("taps"))
                eo.taps.push_back(t + 1);  // a tap is the next layer's attention input
        return eo;
    }
    explicit q4_engine(const q4_options& o) : f(o.model), e(opts(o)), ses(o.sessions), max_ctx(o.max_ctx) {
        const q4::DeviceTable emb = e.token_embedding();
        if (o.drafter != nullptr)
            d = std::make_unique<q4::Drafter>(
                o.drafter,
                q4::DrafterTarget{emb.data, emb.type, emb.row_bytes, &f, o.draft_vocab, o.expert_vram_mib > 0},
                o.sessions);
        // plus what the first steps still allocate (their graphs, about 150 MiB measured)
        if (o.vram_free_mib > 0)
            e.fit_vram((uint64_t)(o.vram_free_mib + 256) << 20,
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
        if (o == nullptr || o->model == nullptr || (o->drafter == nullptr) != (o->draft_vocab == nullptr))
            throw std::runtime_error("q4_open: a model, and a drafter with its draft_vocab or neither");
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
int q4_session_ctx(const q4_engine* e, int session) {
    return session >= 0 && session < (int)e->ses.size() ? e->e.session_ctx(session) : -1;
}
int q4_vram_cells(const q4_engine* e) {
    return e->e.vram_cells();
}
int q4_sessions(const q4_engine* e) {
    return (int)e->ses.size();
}
int q4_position(const q4_engine* e, int session) {
    return session >= 0 && session < (int)e->ses.size() ? e->e.pos(session) : -1;
}

int q4_feed(q4_engine* E, int session, const int32_t* tokens, int n, const q4_sampling* s, int32_t* next, char* err,
            size_t len) {
    return q4_feed_marked(E, session, tokens, n, nullptr, nullptr, 0, s, next, err, len);
}

int q4_feed_marked(q4_engine* E, int session, const int32_t* tokens, int n, const int* marks, const int* ids,
                   int nmarks, const q4_sampling* s, int32_t* next, char* err, size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        if (n < 1 || tokens == nullptr || s == nullptr || next == nullptr)
            throw std::runtime_error("q4_feed: tokens, a sampler and next are needed");
        constexpr int kSnaps = 8;
        const int start = E->e.pos(session);
        if (nmarks < 0 || nmarks > kSnaps || (nmarks > 0 && (marks == nullptr || ids == nullptr)))
            throw std::runtime_error("q4_feed: up to 8 marks, each with its checkpoint id");
        for (int m = 0; m < nmarks; ++m)
            if (marks[m] <= start || marks[m] > start + n || (marks[m] - start) % MAXROWS != 0 ||
                (m > 0 && marks[m] <= marks[m - 1]))
                throw std::runtime_error("q4_feed: marks ascend in the feed, each a multiple of 16 on from its start");
        se.seed_once(*s);
        const size_t look0 = se.look.size();
        for (int i = 0; i < n; ++i) se.look.push(tokens[i]);
        // a mark's checkpoint has no pending token (a feed always follows its restore)
        auto saved = [&](int m) { se.saved[ids[m]] = {-1, look0 + (size_t)(marks[m] - start)}; };
        float v[MAXROWS * TOPN];
        int32_t id[MAXROWS * TOPN];
        // a draft attends the kWindow positions before it and a row's K/V come from its own taps: rows before the last
        // kWindow of the feed are skipped
        const int keep = E->e.pos(session) + n - q4::Drafter::kWindow;
        // groups or chunks a layer at a time, the rest in steps; the drafter's context 16 rows at a time. A mark in a
        // group is its snapshot; a chunk or step stops at one, saved there.
        for (int i = 0, T = 0, mi = 0; i < n; i += T) {
            const int p0 = E->e.pos(session), G = E->e.group_chunks();
            int snaps[kSnaps], ns = 0;
            for (int m = mi; m < nmarks && ns < kSnaps; ++m) snaps[ns++] = marks[m] - p0;
            const int gn = G > 1 ? q4::Engine::group_plan(n - i, G, snaps, ns) : 0;
            const int C = std::min(q4::Engine::chunk_size(n - i), mi < nmarks ? marks[mi] - p0 : n);
            if (gn > 0) {
                T = gn;
                int taken = 0;
                while (taken < ns && snaps[taken] <= T) ++taken;
                E->e.prefill_group(session, tokens + i, T, snaps, ids + mi, taken);
                if (i + T < n) E->e.prestage_group(session, tokens + i + T, n - i - T);
                for (; taken > 0; --taken) saved(mi++);
                for (int r = 0; r < T && E->d; r += MAXROWS)
                    if (p0 + r + MAXROWS > keep)
                        E->d->context(E->e.group_taps(r), MAXROWS, p0 + r, E->e.stream(), session);
            } else if (C > 0) {
                T = C;
                E->e.prefill_chunk(session, tokens + i, C);
                for (int r = 0; r < C && E->d; r += MAXROWS)
                    if (p0 + r + MAXROWS > keep)
                        E->d->context(E->e.chunk_taps() + (size_t)r * E->ntap * 2048, MAXROWS, p0 + r, E->e.stream(),
                                      session);
            } else {
                T = std::min({MAXROWS, n - i, mi < nmarks ? marks[mi] - p0 : n});
                const int32_t* tk[MAXS] = {};
                int Ts[MAXS] = {};
                tk[session] = tokens + i, Ts[session] = T;
                E->e.step_batch(tk, Ts, false);
                if (E->d && p0 + T > keep) E->d->context(E->e.taps(), T, p0, E->e.stream(), session);
            }
            if (mi < nmarks && E->e.pos(session) == marks[mi]) {
                E->e.save(session, ids[mi]);
                saved(mi++);
            }
            if (i + T == n) {
                const int last = std::min(T, MAXROWS) - 1;  // a chunk leaves its last 16 rows
                E->e.topn(v, id);
                se.pending = draw(dist(v + last * TOPN, id + last * TOPN, *s), se.rng);
            }
        }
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
        q4::DraftSampling dsamp[MAXS];
        for (int i = 0; i < n; ++i)
            if (s[i].temperature > 0.0f)
                dsamp[i] = q4::DraftSampling{s[i].temperature, s[i].top_p, std::min(s[i].top_k, TOPK_DRAFT),
                                             (uint32_t)E->ses[slot[i]].rng.next()};
        if (E->d) E->d->draft_batch(slot, anchor, at, n, dsamp);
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
            const auto sure = [&](const float* p) {
                int w = 0;
                for (double c = 1.0; w < K && p[w] >= DRAFT_CONF && c * p[w] >= ROW_MIN[n > 1];) c *= p[w++];
                return w;
            };
            // the copy is checked against the greedy walk: a choice made on drawn drafts would bias the ones left
            const int32_t* gd = nullptr;
            const float* gp = nullptr;
            int gw = 0;
            if (E->d) {
                E->d->read(dr[i], pr[i], slot[i], sampled ? &dq[i] : nullptr);
                want[i] = sure(pr[i]);
                gd = sampled ? dq[i].best : dr[i];
                gp = sampled ? dq[i].best_p : pr[i];
                gw = sampled ? sure(gp) : want[i];
            }
            se.look.push(anchor[i]);
            int32_t cp[MAXD];
            const int kc = se.look.drafts(LOOKUP_MIN, MAXD, cp);
            int agree = 0;
            while (agree < std::min(gw, kc) && cp[agree] == gd[agree]) ++agree;
            // with no drafter every copy is a draft
            if (kc > gw && (!E->d || (gw > 0 && agree == gw) || gp[0] < LOOKUP_DOUBT)) {
                std::copy(cp, cp + kc, dr[i]);
                std::fill(pr[i], pr[i] + kc, (float)se.copy_rate);
                want[i] = kc, copied[i] = true;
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
            for (; m < k[i] && nt < 0; ++m) {
                const Dist pd = dist(v + (base + m) * TOPN, id + (base + m) * TOPN, s[i]);
                nt = sampled ? q4::verify_drawn(pd, dq[i].tok[m], dq[i].q[m], TOPK_DRAFT, dr[i][m], dq[i].of[m], se.rng)
                             : q4::verify_fixed(pd, dr[i][m], se.rng);
            }
            if (nt >= 0) --m;
            if (nt < 0) nt = draw(dist(v + (base + m) * TOPN, id + (base + m) * TOPN, s[i]), se.rng);
            for (int j = 0; j < m; ++j) out[i * Q4_DECODE_MAX + j] = dr[i][j];
            out[i * Q4_DECODE_MAX + m] = nt;
            nout[i] = m + 1;
            for (int j = 0; j < m; ++j) se.look.push(dr[i][j]);
            if (copied[i]) se.copy_rate = q4::Lookup::rate_after(se.copy_rate, m, k[i]);
            acc[slot[i]] = m + 1;
            if (E->d) E->d->context(E->e.taps() + (size_t)base * E->ntap * 2048, m + 1, at[i], E->e.stream(), slot[i]);
            se.pending = nt;
        }
        E->e.accept_batch(acc);
        // every 16 rounds (about half a second) at most 96 swaps (about 20 ms of copies): a new kind of text settles
        // within its first few hundred tokens, and a settled one swaps little
        if (++E->rounds % 16 == 0) E->e.adapt_experts(96);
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
int q4_expert_counts(q4_engine* E, uint64_t* out, size_t n, char* err, size_t len) {
    return guard(err, len, [&] {
        const std::vector<uint64_t> c = E->e.expert_counts();
        if (out == nullptr || n < c.size()) throw std::runtime_error("q4_expert_counts: room for 10240 counts needed");
        std::copy(c.begin(), c.end(), out);
    });
}
int q4_reset(q4_engine* E, int session, char* err, size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        E->e.reset(session);
        se = Session{};
    });
}

}  // extern "C"
