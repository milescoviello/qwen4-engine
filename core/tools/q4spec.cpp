// q4spec: greedy decoding with the DFlash2 drafter against plain greedy decoding of the same prompt; the two must
// give the same tokens. Prints tokens per round and tok/s.
//   q4spec MODEL.gguf PACK VOCAB PROMPT.ids N [CONTINUATION.ids]
// With a continuation the drafts are judged against it instead of the engine's argmax (a replay: the same text and
// the same rounds whatever the rounding of this build), for comparing speed across builds. For long prompts:
// Q4_SKIP_GREEDY=1 runs only the drafted pass (no equality check), Q4_VRAM_CELLS=N keeps N K/V cells a layer in VRAM
// and the rest in pinned host memory; the context fits the prompt and N.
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

namespace {

using Clock = std::chrono::steady_clock;

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("q4spec: cannot open " + path);
    std::vector<int32_t> ids;
    for (std::string x; std::getline(f, x, ',');) ids.push_back(std::stoi(x));
    return ids;
}

// the prompt in windows of up to 16; returns the argmax after its last token
int32_t prefill(q4::Engine& e, const std::vector<int32_t>& p, q4::Drafter* d) {
    int32_t a[16] = {};
    for (size_t i = 0; i < p.size(); i += 16) {
        const int T = (int)std::min<size_t>(16, p.size() - i);
        e.forward_device(p.data() + i, T);
        if (d != nullptr) d->context(e.taps(), T, (int)i, e.stream());
        e.argmax(a);
        if ((i + T) % 65536 < 16 && p.size() > 65536) std::fprintf(stderr, "prefill %zu / %zu\n", i + T, p.size());
        if (i + T == p.size()) return a[T - 1];
    }
    throw std::runtime_error("q4spec: empty prompt");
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
    q4::EngineOptions o;
    o.gguf = argv[1];
    o.max_ctx = std::max(2048, ((int)prompt.size() + n + 32 + 63) / 64 * 64);
    if (const char* v = std::getenv("Q4_VRAM_CELLS")) o.vram_cells = std::atoi(v);
    for (int t : probe.cfg_ints("taps")) o.taps.push_back(t + 1);  // a tap is the next layer's attention input
    q4::Engine e(o);
    q4::GgufFile f(argv[1]);
    const q4::DeviceTable emb = e.token_embedding();
    q4::Drafter d(argv[2], q4::DrafterTarget{emb.data, emb.type, emb.row_bytes, &f, argv[3]});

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
    int vT[9] = {};
    const auto t0 = Clock::now();
    while ((int)out.size() < n) {
        int32_t dr[q4::Drafter::kDrafts], a[q4::Drafter::kBlock];
        float pr[q4::Drafter::kDrafts];
        d.draft(out.back(), s);
        d.read(dr, pr);
        int k = 0;
        while (k < q4::Drafter::kDrafts && pr[k] >= conf) ++k;
        int32_t w[q4::Drafter::kBlock] = {out.back()};
        std::copy(dr, dr + k, w + 1);
        e.verify(w, k + 1);
        e.argmax(a);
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
        s += m + 1;
        drafted += k;
        ++rounds;
    }
    const double spec_s = std::chrono::duration<double>(Clock::now() - t0).count();
    int same = 0;
    while (same < n && out[same] == ref[same]) ++same;
    const int gen = (int)out.size() - 1;
    if (!skip_greedy) std::printf("plain greedy: %d tokens, %.1f tok/s\n", n, (n - 1) / ref_s);
    std::printf(
        "with drafts:  %d rounds, %.2f tokens a round, %.2f drafts verified a round, %.2f ms a round, %.1f tok/s\n",
        rounds, (double)gen / rounds, (double)drafted / rounds, 1e3 * spec_s / rounds, gen / spec_s);
    if (!skip_greedy) std::printf("tokens equal to plain greedy: %d of %d\n", same, n);
    std::printf("verify GPU %.2f ms a round; windows:", vgpu / rounds);
    for (int t = 1; t <= 8; ++t) std::printf(" T%d=%d", t, vT[t]);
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
