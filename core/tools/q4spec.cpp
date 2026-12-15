// q4spec: greedy decoding with the DFlash2 drafter against plain greedy decoding of the same prompt; the two must
// give the same tokens. Prints tokens per round and tok/s.
//   q4spec MODEL.gguf PACK VOCAB PROMPT.ids N [CONTINUATION.ids]
// With a continuation the drafts are judged against it instead of the engine's argmax (a replay: the same text and
// the same rounds whatever the rounding of this build), for comparing speed across builds. For long prompts:
// Q4_SKIP_GREEDY=1 runs only the drafted pass (no equality check), Q4_VRAM_CELLS=N keeps N K/V cells a layer in VRAM
// and the rest in pinned host memory; the context fits the prompt and N. Q4_SESSIONS=n (2 to 4) runs n sessions on
// the prompt cut 5 tokens shorter each: each alone by plain greedy as session 0, then all of them together in batched
// steps (one draft and one verify a step for every session, the step's 16 rows shared as q4_decode shares them); each
// must give its plain greedy tokens. Drafts are verified up to the first under Q4_DRAFT_CONF (0.4) and only while the
// chance every draft so far is kept stays at least Q4_ROW_MIN (0.3 for one session, 0.4 for more, as q4_decode).
// Prints how many drafts each round kept.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "df2.hpp"
#include "df2pack.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "lookup.hpp"

// libcudart's profiler range calls (not every toolkit install has cuda_profiler_api.h)
extern "C" cudaError_t cudaProfilerStart();
extern "C" cudaError_t cudaProfilerStop();

namespace {

using Clock = std::chrono::steady_clock;

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("q4spec: cannot open " + path);
    std::vector<int32_t> ids;
    for (std::string x; std::getline(f, x, ',');) ids.push_back(std::stoi(x));
    return ids;
}

// the prompt in chunks, the rest in windows of up to 16; returns the argmax after its last token
int32_t prefill(q4::Engine& e, const std::vector<int32_t>& p, q4::Drafter* d) {
    constexpr int NTAP = 5, NE = 2048;
    int32_t a[16] = {};
    size_t i = 0;
    // chunks while a token is left for the steps (the drafter's context from the chunk's taps, 16 rows a call)
    for (int C; (C = q4::Engine::chunk_size(p.size() - 1 - i)) > 0; i += C) {
        e.prefill_chunk(0, p.data() + i, C);
        if (d != nullptr)
            for (int r = 0; r < C; r += 16)
                d->context(e.chunk_taps() + (size_t)r * NTAP * NE, 16, (int)i + r, e.stream());
        if ((i + C) % 65536 < (size_t)C && p.size() > 65536)
            std::fprintf(stderr, "prefill %zu / %zu\n", i + C, p.size());
    }
    for (; i < p.size(); i += 16) {
        const int T = (int)std::min<size_t>(16, p.size() - i);
        e.forward_device(p.data() + i, T);
        if (d != nullptr) d->context(e.taps(), T, (int)i, e.stream());
        e.argmax(a);
        if ((i + T) % 65536 < 16 && p.size() > 65536) std::fprintf(stderr, "prefill %zu / %zu\n", i + T, p.size());
        if (i + T == p.size()) return a[T - 1];
    }
    throw std::runtime_error("q4spec: empty prompt");
}

// n sessions in batched steps against each alone; returns 0 when every session gives its plain greedy tokens
int multi(int ns, q4::Engine& e, q4::Drafter& d, const std::vector<int32_t>& prompt, int n, float conf, bool perturb,
          int lookup_min, float lookup_doubt) {
    // a row only while the chance every draft so far is kept is at least Q4_ROW_MIN (default 0.4, as q4_decode)
    const double row_min = std::getenv("Q4_ROW_MIN") ? std::atof(std::getenv("Q4_ROW_MIN")) : 0.4;
    constexpr int NTAP = 5, NE = 2048, K = q4::Drafter::kDrafts, MAXS = q4::Drafter::kMaxSessions;
    std::vector<std::vector<int32_t>> pr(ns), ref(ns), out(ns);
    for (int s = 0; s < ns; ++s) {
        pr[s].assign(prompt.begin(), prompt.end() - 5 * s);
        e.reset();
        ref[s] = {prefill(e, pr[s], nullptr)};
        while ((int)ref[s].size() < n) {
            int32_t a;
            e.forward_device(&ref[s].back(), 1);
            e.argmax(&a);
            ref[s].push_back(a);
        }
    }
    e.reset();
    std::vector<int> pos(ns);
    std::vector<q4::Lookup> look(ns);
    std::vector<double> copy_rate(ns, 0.9);
    // each session's prompt as the server reads it (q4_feed): chunks, the tail in windows of up to 16 (its rows
    // only), the drafter's context alongside
    for (int s = 0; s < ns; ++s) {
        int32_t a[16];
        for (size_t i = 0, T = 0; i < pr[s].size(); i += T) {
            const int C = q4::Engine::chunk_size(pr[s].size() - i);
            if (C > 0) {
                T = C;
                e.prefill_chunk(s, pr[s].data() + i, C);
                for (int r = 0; r < C; r += 16)
                    d.context(e.chunk_taps() + (size_t)r * NTAP * NE, 16, (int)i + r, e.stream(), s);
            } else {
                T = std::min<size_t>(16, pr[s].size() - i);
                const int32_t* tk[MAXS] = {};
                int Ts[MAXS] = {};
                tk[s] = pr[s].data() + i, Ts[s] = (int)T;
                e.step_batch(tk, Ts, false);
                d.context(e.taps(), (int)T, (int)i, e.stream(), s);
            }
            e.argmax(a);
            if (i + T == pr[s].size()) out[s] = {a[std::min<size_t>(T, 16) - 1]};
        }
        pos[s] = (int)pr[s].size();
        for (int32_t t : pr[s]) look[s].push(t);
        look[s].push(out[s][0]);
    }
    int rounds = 0, rows = 0, gen = 0;
    double vgpu = 0, draft_s = 0.0, verify_s = 0.0;
    e.warm();  // the graphs built before the clock starts, as in a server that has run a while
    d.warm();
    cudaProfilerStart();
    const auto t0 = Clock::now();
    for (;;) {
        int32_t dr[MAXS][15], w[MAXS][16], a[16];
        int Ts[MAXS] = {};
        const int32_t* tk[MAXS] = {};
        int live = 0, sl[MAXS], an[MAXS], at[MAXS];
        for (int s = 0; s < ns; ++s)
            if ((int)out[s].size() < n) sl[live] = s, an[live] = out[s].back(), at[live] = pos[s], ++live;
        if (live == 0) break;
        // as the server does: each session's anchor and copy rows of the PLE table requested before the drafter runs
        for (int i = 0; i < live; ++i) {
            int32_t pw[16] = {an[i]};
            const int kc = lookup_min > 0 ? look[sl[i]].drafts(lookup_min, 15, pw + 1) : 0;
            e.prefetch_rows(sl[i], pw, kc + 1);
        }
        const auto h0 = Clock::now();
        d.draft_batch(sl, an, at, live);
        // as the server does (q4_decode): each session's drafts within conf and row_min, or a copy from its context;
        // past the step's 16 rows, the likeliest kept first
        float pr[MAXS][15] = {};
        int want[MAXS] = {}, kk[MAXS] = {};
        bool copied[MAXS] = {};
        double kept[MAXS];
        for (int s = 0; s < ns; ++s) {
            if ((int)out[s].size() >= n) continue;
            d.read(dr[s], pr[s], s);
            for (double c = 1.0; want[s] < K && pr[s][want[s]] >= conf && c * pr[s][want[s]] >= row_min;)
                c *= pr[s][want[s]++];
            int32_t cp[15];
            const int kc = lookup_min > 0 ? look[s].drafts(lookup_min, 15, cp) : 0;
            int agree = 0;
            while (agree < std::min(want[s], kc) && cp[agree] == dr[s][agree]) ++agree;
            if (kc > want[s] && ((want[s] > 0 && agree == want[s]) || pr[s][0] < lookup_doubt)) {
                std::copy(cp, cp + kc, dr[s]);
                std::fill(pr[s], pr[s] + kc, (float)copy_rate[s]);
                want[s] = kc, copied[s] = true;
            }
            kept[s] = 1.0;
        }
        draft_s += std::chrono::duration<double>(Clock::now() - h0).count();
        for (int budget = 16 - live; budget > 0; --budget) {
            int best = -1;
            for (int s = 0; s < ns; ++s)
                if (kk[s] < want[s] && (best < 0 || kept[s] * pr[s][kk[s]] > kept[best] * pr[best][kk[best]])) best = s;
            if (best < 0) break;
            kept[best] *= pr[best][kk[best]];
            ++kk[best];
        }
        for (int s = 0; s < ns; ++s) {
            if ((int)out[s].size() >= n) continue;
            w[s][0] = out[s].back();
            std::copy(dr[s], dr[s] + kk[s], w[s] + 1);
            tk[s] = w[s], Ts[s] = kk[s] + 1;
        }
        const auto h1 = Clock::now();
        e.step_batch(tk, Ts, true);
        e.argmax(a);
        verify_s += std::chrono::duration<double>(Clock::now() - h1).count();
        vgpu += e.last_gpu_ms();
        int ns_[MAXS] = {}, r0 = 0;
        for (int s = 0; s < ns; ++s) {
            if (Ts[s] == 0) continue;
            int m = 0;
            while (m < Ts[s] - 1 && a[r0 + m] == dr[s][m]) ++m;
            if (perturb && m < Ts[s] - 1) {
                ++m;  // the negative control: keep a draft the target rejected
                perturb = false;
            }
            d.context(e.taps() + (size_t)r0 * NTAP * NE, m + 1, pos[s], e.stream(), s);
            for (int i = 0; i < m; ++i) out[s].push_back(dr[s][i]);
            out[s].push_back(a[r0 + m]);
            for (int i = 0; i <= m; ++i) look[s].push(out[s][out[s].size() - 1 - m + i]);
            if (copied[s]) copy_rate[s] = q4::Lookup::rate_after(copy_rate[s], m, kk[s]);
            ns_[s] = m + 1;
            pos[s] += m + 1;
            gen += m + 1;
            r0 += Ts[s];
        }
        e.accept_batch(ns_);
        rows += r0;
        ++rounds;
    }
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    cudaProfilerStop();
    bool ok = true;
    for (int s = 0; s < ns; ++s) {
        int same = 0;
        while (same < n && out[s][same] == ref[s][same]) ++same;
        std::printf("session %d: prompt %zu, tokens equal to its plain greedy: %d of %d\n", s, pr[s].size(), same, n);
        ok = ok && same == n;
    }
    std::printf("%d sessions batched: %d steps, %.2f rows a step, %.2f ms a step (GPU %.2f), %.1f tok/s in all\n", ns,
                rounds, (double)rows / rounds, 1e3 * sec / rounds, vgpu / rounds, gen / sec);
    std::printf("step wall: draft %.2f ms (drafts read, lookups), verify %.2f ms (GPU %.2f), the rest %.2f\n",
                1e3 * draft_s / rounds, 1e3 * verify_s / rounds, vgpu / rounds,
                1e3 * (sec - draft_s - verify_s) / rounds);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: q4spec MODEL.gguf PACK VOCAB PROMPT.ids N\n");
        return 2;
    }
    const std::vector<int32_t> prompt = read_ids(argv[4]);
    const int n = std::atoi(argv[5]);
    const std::vector<int32_t> cont = argc > 6 ? read_ids(argv[6]) : std::vector<int32_t>{};
    if (!cont.empty() && (int)cont.size() < n) throw std::runtime_error("q4spec: the continuation is shorter than N");
    // drafts are verified up to the first one the selector gives less than this probability
    const float conf = std::getenv("Q4_DRAFT_CONF") ? (float)std::atof(std::getenv("Q4_DRAFT_CONF")) : 0.4f;
    bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    q4::Df2Pack probe(argv[2]);
    const bool skip_greedy = std::getenv("Q4_SKIP_GREEDY") != nullptr;
    // a draft verified only while the chance all drafts up to it are kept is at least Q4_ROW_MIN (default 0.3 for one
    // session, as q4_decode)
    const double row_min = std::getenv("Q4_ROW_MIN") ? std::atof(std::getenv("Q4_ROW_MIN")) : 0.3;
    // drafts copied from the context when its last Q4_LOOKUP or more tokens appeared before (0: none) and the drafter
    // gives its first less than Q4_LOOKUP_DOUBT or the copy agrees with its sure drafts (defaults as q4_decode)
    const int lookup_min = std::getenv("Q4_LOOKUP") ? std::atoi(std::getenv("Q4_LOOKUP")) : 8;
    const float lookup_doubt = std::getenv("Q4_LOOKUP_DOUBT") ? (float)std::atof(std::getenv("Q4_LOOKUP_DOUBT")) : 0.5f;
    const int ns = std::getenv("Q4_SESSIONS") ? std::atoi(std::getenv("Q4_SESSIONS")) : 1;
    q4::EngineOptions o;
    o.gguf = argv[1];
    o.slots = ns;
    o.max_ctx = std::max(2048, ((int)prompt.size() + n + 32 + 63) / 64 * 64);
    if (const char* v = std::getenv("Q4_VRAM_CELLS")) o.vram_cells = std::atoi(v);
    for (int t : probe.cfg_ints("taps")) o.taps.push_back(t + 1);  // a tap is the next layer's attention input
    q4::Engine e(o);
    q4::GgufFile f(argv[1]);
    const q4::DeviceTable emb = e.token_embedding();
    q4::Drafter d(argv[2], q4::DrafterTarget{emb.data, emb.type, emb.row_bytes, &f, argv[3]}, ns);
    if (ns > 1) return multi(ns, e, d, prompt, n, conf, perturb, lookup_min, lookup_doubt);

    // plain greedy
    std::vector<int32_t> ref{skip_greedy ? 0 : prefill(e, prompt, nullptr)};
    const auto r0 = Clock::now();
    while (!skip_greedy && (int)ref.size() < n) {
        int32_t a;
        e.forward_device(&ref.back(), 1);
        e.argmax(&a);
        ref.push_back(a);
    }
    const double ref_s = std::chrono::duration<double>(Clock::now() - r0).count();

    // with the drafter
    e.reset();
    std::vector<int32_t> out{prefill(e, prompt, &d)};
    if (!cont.empty()) out[0] = cont[0];
    int s = (int)prompt.size(), rounds = 0, drafted = 0;
    double vgpu = 0;
    int vT[17] = {}, acc[16] = {}, looked = 0, look_kept = 0;
    q4::Lookup look;
    if (lookup_min > 0) {
        for (int32_t t : prompt) look.push(t);
        look.push(out[0]);
    }
    e.warm();  // the graphs built before the clock starts, as in a server that has run a while
    d.warm();
    cudaProfilerStart();  // the drafted rounds only, for nsys --capture-range=cudaProfilerApi
    const double ple0 = e.ple_host_ms();
    double draft_s = 0.0, verify_s = 0.0;
    const auto t0 = Clock::now();
    while ((int)out.size() < n) {
        int32_t dr[15], cp[15], a[16];
        float pr[q4::Drafter::kDrafts];
        const auto h0 = Clock::now();
        const int kc = lookup_min > 0 ? look.drafts(lookup_min, 15, cp) : 0;
        int32_t pw[16] = {out.back()};
        std::copy(cp, cp + kc, pw + 1);
        e.prefetch_rows(0, pw, kc + 1);
        d.draft(out.back(), s);
        d.read(dr, pr);
        const auto h1 = Clock::now();
        draft_s += std::chrono::duration<double>(h1 - h0).count();
        int k = 0;
        double cum = 1.0;  // the chance every draft so far is kept
        while (k < q4::Drafter::kDrafts && pr[k] >= conf && cum * pr[k] >= row_min) cum *= pr[k++];
        // a copy replaces the drafts when it agrees with every draft the drafter is sure of (or the drafter doubts its
        // first) and runs longer
        int agree = 0;
        while (agree < std::min(k, kc) && cp[agree] == dr[agree]) ++agree;
        const bool copied = kc > k && ((k > 0 && agree == k) || pr[0] < lookup_doubt);
        if (copied) {
            std::copy(cp, cp + kc, dr);
            k = kc;
        }
        looked += copied;
        int32_t w[16] = {out.back()};
        std::copy(dr, dr + k, w + 1);
        const auto h2 = Clock::now();
        e.verify(w, k + 1);
        e.argmax(a);
        verify_s += std::chrono::duration<double>(Clock::now() - h2).count();
        vgpu += e.last_gpu_ms();
        vT[k + 1] += 1;
        if (!cont.empty())  // replay: the target's choice is the continuation's next token
            for (int i = 0; i <= k; ++i) a[i] = cont[std::min((int)out.size() + i, n - 1)];
        int m = 0;
        while (m < k && a[m] == dr[m]) ++m;
        if (perturb && m < k) {
            ++m;  // the negative control: keep a draft the target rejected
            perturb = false;
        }
        // the accepted rows' taps into the drafter, then the commit beside the next draft
        d.context(e.taps(), m + 1, s, e.stream());
        e.accept(m + 1);
        for (int i = 0; i < m; ++i) out.push_back(dr[i]);
        out.push_back(a[m]);
        if (lookup_min > 0)
            for (int i = 0; i <= m; ++i) look.push(out[out.size() - 1 - m + i]);
        look_kept += copied ? m : 0;
        s += m + 1;
        drafted += k;
        ++acc[m];
        ++rounds;
    }
    const double spec_s = std::chrono::duration<double>(Clock::now() - t0).count();
    cudaProfilerStop();
    int same = 0;
    while (same < n && out[same] == ref[same]) ++same;
    const int gen = (int)out.size() - 1;
    if (!skip_greedy) std::printf("plain greedy: %d tokens, %.1f tok/s\n", n, (n - 1) / ref_s);
    std::printf(
        "with drafts:  %d rounds, %.2f tokens a round, %.2f drafts verified a round, %.2f ms a round, %.1f tok/s\n",
        rounds, (double)gen / rounds, (double)drafted / rounds, 1e3 * spec_s / rounds, gen / spec_s);
    if (!skip_greedy) std::printf("tokens equal to plain greedy: %d of %d\n", same, n);
    std::printf("round wall: draft %.2f ms, verify %.2f ms (GPU %.2f, PLE rows on the host %.3f), the rest %.2f\n",
                1e3 * draft_s / rounds, 1e3 * verify_s / rounds, vgpu / rounds, (e.ple_host_ms() - ple0) / rounds,
                1e3 * (spec_s - draft_s - verify_s) / rounds);
    std::printf("verify GPU %.2f ms a round; windows:", vgpu / rounds);
    for (int t = 1; t <= 16; ++t)
        if (vT[t]) std::printf(" T%d=%d", t, vT[t]);
    std::printf("; drafts kept:");
    for (int m = 0; m <= 15; ++m)
        if (acc[m]) std::printf(" %d=%d", m, acc[m]);
    if (lookup_min > 0) std::printf("; copied drafts in %d rounds, %d kept", looked, look_kept);
    std::printf("\n");
    if (const char* dump = std::getenv("Q4_SPEC_DUMP")) {  // the greedy tokens (drafted ones if skipped), to compare
        const std::vector<int32_t>& g = skip_greedy ? out : ref;
        std::FILE* df = std::fopen(dump, "w");
        if (df == nullptr) throw std::runtime_error(std::string("q4spec: cannot write ") + dump);
        for (int i = 0; i < n; ++i) std::fprintf(df, i ? ",%d" : "%d", g[i]);
        std::fclose(df);
    }
    const bool ok = cont.empty() && !skip_greedy ? same == n : true;
    if (!cont.empty()) std::printf("replay of the given continuation: no equality check\n");
    if (skip_greedy) std::printf("drafted pass only: no equality check\n");
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
