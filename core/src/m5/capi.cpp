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

constexpr int TOPN = m5::TOP_N;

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
    bool profile = false;       // M5_PROFILE: each prompt read's time by kind of block, and decoding's, to stderr
    int drafts = 0;             // M5_DRAFT: the most drafts a decode round makes with the MTP block (0: none)
    float draft_p = 0.5f;       // M5_DRAFT_P: the drafter's probability a draft needs to be verified
    std::vector<float> vtop_v;  // a verification's rows: their TOPN largest logits and their ids
    std::vector<int32_t> vtop_i;
    uint64_t drafted_tokens = 0, kept_tokens = 0;
    uint64_t made_at[m5::Engine::VMAX] = {}, kept_at[m5::Engine::VMAX] = {};
    double draft_s = 0, verify_s = 0;
    // decoding since the last report (M5_PROFILE): tokens, time, and the counters at its start
    int dec_n = 0;
    double dec_s = 0;
    m5::Stats dec_a{};
    m5::StoreStats dec_sa{};
    void decode_report() {
        if (!profile || dec_n == 0) return;
        const m5::Stats& b = e->stats();
        const m5::StoreStats& sb = e->store_stats();
        std::fprintf(stderr,
                     "m5: decoded %d tokens in %.2f s (%.1f tok/s): waiting for routing %.2f s, RAM reads %.2f s, CPU "
                     "experts %.2f s; %llu of %llu experts missed VRAM (%llu of them read by the GPU from RAM, the "
                     "rest on the CPU: %.0f%% "
                     "of their hidden columns read), %llu disk "
                     "reads (%llu of experts RAM had held); GPU busy %.2f s before routing, %.2f s after, idle %.2f s "
                     "between, waiting for the CPU "
                     "experts %.2f s\n",
                     dec_n, dec_s, dec_n / dec_s, b.t_route - dec_a.t_route, b.t_ram - dec_a.t_ram,
                     b.t_cpu - dec_a.t_cpu, (unsigned long long)(b.cpu_experts - dec_a.cpu_experts),
                     (unsigned long long)(b.expert_uses - dec_a.expert_uses),
                     (unsigned long long)(b.gpu_ram_experts - dec_a.gpu_ram_experts),
                     b.cpu_cols > dec_a.cpu_cols
                         ? 100.0 * double(b.cpu_cols_read - dec_a.cpu_cols_read) / double(b.cpu_cols - dec_a.cpu_cols)
                         : 0.0,
                     (unsigned long long)(sb.disk_reads - dec_sa.disk_reads),
                     (unsigned long long)(sb.disk_rereads - dec_sa.disk_rereads), b.g_pre - dec_a.g_pre,
                     b.g_post - dec_a.g_post, b.g_gap - dec_a.g_gap, b.g_wait - dec_a.g_wait);
        if (drafts > 0) {
            const uint64_t rounds = made_at[0];
            uint64_t steps = 0;
            for (uint64_t m : made_at) steps += m;
            std::fprintf(stderr, "m5: drafting so far: %.3f ms a draft step, %.3f ms a verification\n",
                         steps ? 1e3 * draft_s / double(steps) : 0.0, rounds ? 1e3 * verify_s / double(rounds) : 0.0);
            std::fprintf(stderr, "m5: drafts so far, kept of made by position:");
            for (int i = 0; i < drafts && i + 1 < m5::Engine::VMAX; ++i)
                std::fprintf(stderr, " %d: %llu of %llu", i + 1, (unsigned long long)kept_at[i],
                             (unsigned long long)made_at[i]);
            std::fprintf(stderr, "\n");
        }
        dec_n = 0, dec_s = 0;
    }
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
    // the distribution the sampler draws from, over the top TOPN of a row of logits
    q4::Dist dist(const float* lg, const q4_sampling& s) {
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + TOPN, order.end(),
                          [&](int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        float v[TOPN];
        for (int i = 0; i < TOPN; ++i) v[i] = lg[order[i]];
        return q4::top_dist(v, order.data(), TOPN, s.temperature, s.top_k, s.top_p, nullptr, -1, nullptr, 0);
    }
    q4::Dist dist_top(int row, const q4_sampling& s) {
        return q4::top_dist(vtop_v.data() + size_t(row) * TOPN, vtop_i.data() + size_t(row) * TOPN, TOPN, s.temperature,
                            s.top_k, s.top_p, nullptr, -1, nullptr, 0);
    }
    // the token drawn from the logits of the last token read
    int32_t draw(const q4_sampling& s) { return q4::draw(dist(logits.data(), s), rng); }
    // a round with drafts: the MTP block's most likely tokens after the pending one, up to `drafts` of them while
    // each is likely enough under the drafter (draft_p), read with it in one pass; each kept with the model's own
    // probability of it (else the token drawn in its place ends the round), and after all of them one drawn: out gets
    // the kept drafts and the new pending token, their count returned (as without drafts in distribution). No draft
    // likely enough: a plain step
    int drafted(const q4_sampling& s, int32_t* out) {
        int32_t t[m5::Engine::VMAX] = {pending};
        int n = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (float p = 1.f; n < drafts; ++n) {
            const int32_t d = e->draft(t[n], n, &p);
            if (p < draft_p) break;
            t[n + 1] = d;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (n == 0) {
            e->feed(&pending, 1, logits.data());
            out[0] = draw(s);
            return 1;
        }
        const int T = n + 1;
        vtop_v.resize(size_t(T) * TOPN);
        vtop_i.resize(size_t(T) * TOPN);
        e->verify_top(t, T, vtop_v.data(), vtop_i.data());
        if (profile) {
            draft_s += std::chrono::duration<double>(t1 - t0).count();
            verify_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        }
        const int kept = q4::settle_round(
            t, T, s.stop, s.n_stop, [&](int i) { return q4::verify_fixed(dist_top(i, s), t[i + 1], rng); },
            [&] { return q4::draw(dist_top(T - 1, s), rng); }, out);
        e->accept(kept);
        drafted_tokens += n, kept_tokens += kept - 1;
        for (int i = 0; i < n; ++i) ++made_at[i], kept_at[i] += i < kept - 1;
        return kept;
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
        if (const char* x = std::getenv("M5_EXPERTS")) mo.experts = x;
        if (const char* k = std::getenv("M5_RAM_KEEP_MIB")) mo.ram_keep_mib = std::atoll(k);
        if (const char* t = std::getenv("M5_CPU_THREADS")) mo.cpu_threads = std::max(1, std::atoi(t));
        // M5_Q8: the BF16 projections as int8 with a scale per 32 (Options::q8 bits: 1 GDP q k v gate, 2 GDP out, 4 the
        // output head)
        if (const char* q = std::getenv("M5_Q8")) mo.q8 = std::atoi(q);
        // M5_HEAT_HALF, M5_HEAT_MARGIN: the session heat's half-life in decoded tokens (1024) and promotion margin
        // (1.15)
        if (const char* h = std::getenv("M5_HEAT_HALF")) mo.heat_half_life = std::max(1, std::atoi(h));
        if (const char* g = std::getenv("M5_HEAT_MARGIN")) mo.heat_margin = std::atof(g);
        if (const char* g = std::getenv("M5_MTP_FILE")) mo.mtp_file = g;
        if (const char* g = std::getenv("M5_DRAFT_VOCAB")) mo.draft_vocab = g;
        if (const char* g = std::getenv("M5_DRAFT_VOCAB_N")) mo.draft_vocab_n = std::atoi(g);
        if (const char* g = std::getenv("M5_DRAFT_CARD")) mo.draft_card = std::atoi(g) != 0;
        if (const char* g = std::getenv("M5_ONE_GRAPH")) mo.one_graph = std::atoi(g) != 0;
        if (const char* g = std::getenv("M5_GPU_RAM")) mo.gpu_ram = std::atoi(g);
        if (const char* g = std::getenv("M5_SMALL_PROMPT")) mo.small_prompt = std::atoi(g);
        if (const char* g = std::getenv("M5_PROMPT_RAM")) mo.prompt_ram = std::max(0, std::atoi(g));
        // M5_RAM_COPIES=1: RAM copies of experts in VRAM kept (by default they give way first when RAM needs a slot)
        if (const char* g = std::getenv("M5_RAM_COPIES")) mo.ram_copies = std::atoi(g) != 0;
        // M5_ACT8=1: a prompt's matmuls take each activation's BF16 rounding alone (8 bits), not the exact split
        if (const char* a = std::getenv("M5_ACT8")) mo.act8 = std::strcmp(a, "0") != 0;
        // M5_INT8=1 (with M5_ACT8): a prompt's int8 and MXFP4 matmuls on the int8 tensor cores (activations int8, a
        // scale per 32)
        if (const char* a = std::getenv("M5_INT8")) mo.int8 = std::strcmp(a, "0") != 0;
        // M5_SPAN: tokens a prompt span reads layer by layer (8192); its workspaces are mapped only while a prompt
        // reads
        if (const char* sp = std::getenv("M5_SPAN")) mo.span = std::max(std::atoi(sp), mo.mix);
        // M5_PROFILE=1: every prompt read reports where its time went (the blocks synchronized, a little slower)
        const char* pf = std::getenv("M5_PROFILE");
        mo.profile = pf != nullptr && std::strcmp(pf, "0") != 0;
        auto* E = new q4_engine;
        E->ctx = o->max_ctx;
        // M5_DRAFT=N (1 to 3): N drafts a decode round from the MTP block, verified in one pass
        if (const char* d = std::getenv("M5_DRAFT")) E->drafts = std::clamp(std::atoi(d), 0, m5::Engine::VMAX - 1);
        // M5_DRAFT_P: the drafter's probability a draft needs to be verified (lower ones end the round's drafts)
        if (const char* d = std::getenv("M5_DRAFT_P")) E->draft_p = float(std::atof(d));
        mo.mtp = E->drafts > 0;  // the block and its buffers only when it drafts (its VRAM is the expert cache's else)
        E->profile = mo.profile;
        E->span = mo.span;
        try {
            E->e = std::make_unique<m5::Engine>(mo);
            E->e->set_drafting(E->drafts > 0);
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
int q4_expert_hits(const q4_engine* e, uint32_t* out, int cap) {
    const std::vector<uint32_t>& h = e->e->expert_uses();
    std::copy_n(h.begin(), std::min<size_t>(h.size(), (size_t)std::max(cap, 0)), out);
    return (int)h.size();
}
int q4_experts_per_layer(const q4_engine*) {
    return m5::geo::NE;
}
int q4_expert_tiers(const q4_engine* e, uint8_t* out, int cap) {
    return e->e->expert_tiers(out, cap);
}
int64_t q4_expert_bytes(const q4_engine*) {
    return (int64_t)m5::geo::SLOT;
}
int q4_expert_lookups(const q4_engine* e, uint64_t* out) {
    const m5::StoreStats& s = e->e->store_stats();
    out[0] = s.vram_hits;
    out[1] = s.ram_hits + s.bank_ram;
    out[2] = s.disk_reads;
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
        E->decode_report();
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
        if (E->profile && E->dec_n == 0) E->dec_a = E->e->stats(), E->dec_sa = E->e->store_stats();
        const auto t0 = std::chrono::steady_clock::now();
        if (E->drafts > 0 && E->e->position() + m5::Engine::VMAX <= E->ctx) {
            nout[0] = E->drafted(s[0], out);
            E->pending = out[nout[0] - 1];
        } else {
            E->e->feed(&E->pending, 1, E->logits.data());
            E->pending = E->draw(s[0]);
            out[0] = E->pending;
            nout[0] = 1;
        }
        if (E->profile) {
            E->dec_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if ((E->dec_n += nout[0]) >= 256) E->decode_report();
        }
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
        E->e->drop_images();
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
        E->e->drop_images();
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
int q4_has_vision(const q4_engine* E) {
    return E->e->has_vision() ? 1 : 0;
}
int q4_image(q4_engine* E, int session, const float* pixels, int h, int w, int skip, char* err, size_t len) {
    int rows = -1;
    const int r = guard(err, len, [&] {
        E->check(session);
        if (pixels == nullptr) throw std::runtime_error("q4_image: no pixels");
        rows = E->e->encode_image(pixels, h, w, skip);
    });
    return r < 0 ? -1 : rows;
}

}  // extern "C"
