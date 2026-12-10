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

namespace {

constexpr int TOPN = 32, MAXS = 4, MAXROWS = 16, K = q4::Drafter::kDrafts;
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

// xoshiro256**, seeded through splitmix64
struct Rng {
    uint64_t s[4] = {};
    void seed(uint64_t x) {
        for (auto& v : s) {
            x += 0x9E3779B97F4A7C15ull;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            v = z ^ (z >> 31);
        }
    }
    uint64_t next() {
        const uint64_t r = ((s[1] * 5) << 7 | (s[1] * 5) >> 57) * 9, t = s[1] << 17;
        s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t, s[3] = s[3] << 45 | s[3] >> 19;
        return r;
    }
    double uniform() { return (next() >> 11) * 0x1.0p-53; }
};

struct Dist {
    std::vector<int32_t> ids;
    std::vector<double> p;
    double of(int32_t t) const {
        for (size_t i = 0; i < ids.size(); ++i)
            if (ids[i] == t) return p[i];
        return 0.0;
    }
};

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

// a draw from d, optionally without token `without`
int32_t draw(const Dist& d, Rng& r, int32_t without = -1) {
    double z = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) z += d.ids[i] == without ? 0.0 : d.p[i];
    double u = r.uniform() * z;
    int32_t last = d.ids[0];
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == without) continue;
        last = d.ids[i];
        if ((u -= d.p[i]) < 0.0) return d.ids[i];
    }
    return last;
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

    static q4::EngineOptions opts(const q4_options& o) {
        q4::Df2Pack probe(o.drafter);
        q4::EngineOptions eo;
        eo.gguf = o.model;
        eo.slots = o.sessions;
        eo.max_ctx = o.max_ctx;
        eo.vram_cells = o.vram_cells;
        for (int t : probe.cfg_ints("taps")) eo.taps.push_back(t + 1);  // a tap is the next layer's attention input
        return eo;
    }
    explicit q4_engine(const q4_options& o) : f(o.model), e(opts(o)), ses(o.sessions), max_ctx(o.max_ctx) {
        const q4::DeviceTable emb = e.token_embedding();
        d = std::make_unique<q4::Drafter>(
            o.drafter, q4::DrafterTarget{emb.data, emb.type, emb.row_bytes, &f, o.draft_vocab}, o.sessions);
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
        // whole chunks a layer at a time, the rest in steps; the drafter's context 16 rows at a time
        constexpr int C = q4::Engine::kChunk;
        for (int i = 0, T = 0; i < n; i += T) {
            const int p0 = E->e.pos(session);
            if (n - i >= C) {
                T = C;
                E->e.prefill_chunk(session, tokens + i);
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
        E->d->draft_batch(slot, anchor, at, n);
        // each session's drafts within DRAFT_CONF and ROW_MIN, or a copy from its context; past the step's rows, the
        // likeliest kept first
        int32_t dr[MAXS][MAXD];
        float pr[MAXS][MAXD];
        int want[MAXS] = {}, k[MAXS] = {};
        bool copied[MAXS] = {};
        double kept[MAXS];
        for (int i = 0; i < n; ++i) {
            Session& se = E->ses[slot[i]];
            E->d->read(dr[i], pr[i], slot[i]);
            for (double c = 1.0; want[i] < K && pr[i][want[i]] >= DRAFT_CONF && c * pr[i][want[i]] >= ROW_MIN[n > 1];)
                c *= pr[i][want[i]++];
            se.look.push(anchor[i]);
            int32_t cp[MAXD];
            const int kc = se.look.drafts(LOOKUP_MIN, MAXD, cp);
            int agree = 0;
            while (agree < std::min(want[i], kc) && cp[agree] == dr[i][agree]) ++agree;
            if (kc > want[i] && ((want[i] > 0 && agree == want[i]) || pr[i][0] < LOOKUP_DOUBT)) {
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
            for (; m < k[i]; ++m) {
                const Dist pd = dist(v + (base + m) * TOPN, id + (base + m) * TOPN, s[i]);
                if (se.rng.uniform() >= pd.of(dr[i][m])) {
                    nt = draw(pd, se.rng, dr[i][m]);
                    break;
                }
            }
            if (nt < 0) nt = draw(dist(v + (base + m) * TOPN, id + (base + m) * TOPN, s[i]), se.rng);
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
int q4_reset(q4_engine* E, int session, char* err, size_t len) {
    return guard(err, len, [&] {
        Session& se = E->at(session);
        E->e.reset(session);
        se = Session{};
    });
}

}  // extern "C"
