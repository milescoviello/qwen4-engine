// mgrun: Muse Glimmer on the engine. Reads the tokens, then:
//   --logits OUT.f32   every position's logits ([n][V]) through 16-token windows, and the last one again through the
//                      prompt path (its largest difference printed)
//   --gen N            N tokens decoded greedily after them, one a step (tok/s)
//   --bench P          a prompt of P tokens read (tok/s), then 64 tokens decoded
//   --drafter PACK     decoding drafted greedily (each round the drafts the model's greedy tokens agree with, then
//                      its own token): tokens a round
//   --act8             prompt matmuls on the int8 tensor cores (8-bit activations)
//   --dump DIR         diagnostic: each block's output rows to DIR/blk<l>.f32, NaN / Inf named by block and op
//   --vram-cells N     diagnostic: at most N positions of the global caches in VRAM (the rest read from pinned RAM)
//   --park-check FILE  with --drafter: the drafts after the tokens, parked to FILE, another conversation read, the
//                      file taken up again: the same drafts (the drafter's context comes back with the file)
// usage: mgrun MODEL.gguf [--ctx N] [--chunk N] [--profile] [--act8] [--drafter PACK] [--logits OUT] [--gen N]
//        [--bench P] [--park-check FILE] TOKEN...
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "mg/engine.hpp"

namespace {

int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[b]) b = i;
    return b;
}

// the drafts after the tokens; then parked, the tokens reversed read in their place, unparked: the drafts again (equal
// when the park file brings the drafter's context back); returns whether they match
bool park_check(mg::Engine& e, const std::vector<int32_t>& toks, const std::string& path) {
    if (!e.drafting() || toks.size() < 2) throw std::runtime_error("--park-check needs --drafter and tokens");
    const int n = (int)toks.size();
    int32_t a[mg::Drafter::kDrafts], b[mg::Drafter::kDrafts];
    float pa[mg::Drafter::kDrafts], pb[mg::Drafter::kDrafts];
    const int32_t next = e.feed(toks.data(), n);
    e.save(1);
    e.draft(next, a, pa);
    e.park({1}, {next}, path);
    e.reset();
    const std::vector<int32_t> other(toks.rbegin(), toks.rend());
    e.feed(other.data(), n);
    const mg::Engine::Unparked u = e.unpark(path, n, {1});
    if (u.position != n || u.pending[u.which] != next) throw std::runtime_error("--park-check: unparked elsewhere");
    e.draft(next, b, pb);
    int same = 0;
    float dp = 0.0f;
    for (int i = 0; i < mg::Drafter::kDrafts; ++i) same += a[i] == b[i], dp = std::max(dp, std::fabs(pa[i] - pb[i]));
    std::printf("park-check: %d of %d drafts the same after unpark, largest probability difference %.2e\n", same,
                mg::Drafter::kDrafts, dp);
    return same == mg::Drafter::kDrafts && dp < 1e-4f;
}

// greedy decoding of n tokens from `next` (the pending token): one a step, or drafted rounds when the engine drafts;
// returns the rounds
int decode(mg::Engine& e, int32_t next, int n, std::vector<int32_t>& out) {
    const int V = mg::geo::V;
    std::vector<float> lg((size_t)mg::Drafter::kBlock * V);
    int rounds = 0;
    while ((int)out.size() < n) {
        int32_t t[mg::Drafter::kBlock] = {next};
        int T = 1;
        if (e.drafting()) {
            int32_t d[mg::Drafter::kDrafts];
            float p[mg::Drafter::kDrafts];
            e.draft(next, d, p);
            for (int i = 0; i < mg::Drafter::kDrafts; ++i) t[T++] = d[i];
        }
        e.verify(t, T, lg.data());
        int kept = 1;
        out.push_back(t[0]);
        while (kept < T && argmax(&lg[(size_t)(kept - 1) * V], V) == t[kept]) out.push_back(t[kept++]);
        e.accept(kept);
        next = argmax(&lg[(size_t)(kept - 1) * V], V);
        ++rounds;
    }
    out.resize(n);
    return rounds;
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void logits_check(mg::Engine& e, const std::vector<int32_t>& toks, const std::string& out) {
    const int n = (int)toks.size(), V = mg::geo::V;
    std::vector<float> all((size_t)n * V);
    for (int t0 = 0; t0 < n; t0 += mg::geo::MAXQT) {
        const int T = std::min(mg::geo::MAXQT, n - t0);
        e.verify(toks.data() + t0, T, all.data() + (size_t)t0 * V);
        e.accept(T);
    }
    for (int t = 0; t < n; ++t)
        std::printf("%d %d %.5f\n", t, argmax(&all[(size_t)t * V], V),
                    all[(size_t)t * V + argmax(&all[(size_t)t * V], V)]);
    std::ofstream f(out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(all.data()), (std::streamsize)all.size() * 4);
    if (!f) throw std::runtime_error("cannot write " + out);
    e.reset();
    std::vector<float> last(V);
    e.feed(toks.data(), n, last.data());
    double md = 0;
    for (int i = 0; i < V; ++i) md = std::max(md, (double)std::fabs(last[i] - all[(size_t)(n - 1) * V + i]));
    std::printf("prompt path vs windows, last position: largest logit difference %.5f\n", md);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: mgrun MODEL.gguf [--ctx N] [--chunk N] [--profile] [--logits OUT] [--gen N] [--bench P] "
                     "TOKEN...\n");
        return 2;
    }
    try {
        mg::Options o;
        o.gguf = argv[1];
        std::string logits, park;
        int gen = 0, bench = 0;
        std::vector<int32_t> toks;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return std::string(argv[++i]);
            };
            if (a == "--ctx")
                o.ctx = std::stoi(val());
            else if (a == "--chunk")
                o.chunk = std::stoi(val());
            else if (a == "--profile")
                o.profile = true;
            else if (a == "--drafter")
                o.drafter = val();
            else if (a == "--act8")
                o.act8 = true;
            else if (a == "--dump")
                o.dump = val();
            else if (a == "--vram-cells")
                o.max_vram_cells = std::stoi(val());
            else if (a == "--logits")
                logits = val();
            else if (a == "--gen")
                gen = std::stoi(val());
            else if (a == "--bench")
                bench = std::stoi(val());
            else if (a == "--park-check")
                park = val();
            else
                toks.push_back(std::stoi(a));
        }
        const double t0 = now();
        mg::Engine e(o);
        std::fprintf(stderr, "loaded in %.1f s\n", now() - t0);
        if (!logits.empty()) {
            if (toks.empty()) throw std::runtime_error("--logits needs tokens");
            logits_check(e, toks, logits);
            e.reset();
        }
        if (!park.empty()) return park_check(e, toks, park) ? 0 : 1;
        if (bench > 0) {
            std::mt19937 rng(1);
            toks.resize(bench);
            for (auto& t : toks) t = 1000 + (int32_t)(rng() % 100000);
            const double a = now();
            int next = e.feed(toks.data(), bench);
            const double b = now();
            std::printf("prompt: %d tokens in %.3f s, %.0f tok/s\n", bench, b - a, bench / (b - a));
            if (o.profile) {
                const mg::Stats& s = e.stats();
                std::printf("  projections %.3f s, attention %.3f s, FFN %.3f s\n", s.t_proj, s.t_attn, s.t_ffn);
            }
            std::vector<int32_t> out;
            const double c = now();
            const int rounds = decode(e, next, 128, out);
            const double d = now();
            uint64_t hash = 1469598103934665603ull;
            for (int32_t t : out) hash = (hash ^ (uint64_t)t) * 1099511628211ull;
            std::printf("decode: 128 tokens at depth %d in %.3f s, %.1f tok/s, %.2f tokens a round (tokens %016llx)\n",
                        bench, d - c, 128 / (d - c), 128.0 / rounds, (unsigned long long)hash);
            return 0;
        }
        if (!toks.empty() && gen > 0) {
            const int next = e.feed(toks.data(), (int)toks.size());
            std::vector<int32_t> out;
            const double a = now();
            const int rounds = decode(e, next, gen, out);
            const double b = now();
            for (int32_t t : out) std::printf("%d ", t);
            std::printf("\n%d tokens in %.3f s, %.1f tok/s, %.2f tokens a round\n", gen, b - a, gen / (b - a),
                        double(gen) / rounds);
        }
    } catch (const std::exception& x) {
        std::fprintf(stderr, "mgrun: %s\n", x.what());
        return 1;
    }
    return 0;
}
