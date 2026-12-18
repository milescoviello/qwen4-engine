// q4prefill: a prompt read in chunks (Engine::prefill_chunk, as chunk_size picks them; the rest in steps) against the
// same prompt read in 16-token steps (the chunks' matmuls on fp16 tensor cores: equal up to rounding): over the last 16
// rows the mean KL of the steps' top 32 against the chunks' logits for those tokens, and their argmaxes; the greedy
// continuations shown; and the speed of both. With Q4_PERTURB the chunked side's last row is changed, which must fail.
// With ORACLE (logits.f32 from position Q4_ORACLE_FROM on, as q4engine reads them) both are also compared with the
// oracle: the last 16 rows of the prompt cut after a whole number of chunks and 16, 144, 272 or 400 tokens (the longer
// tails read as one shorter chunk; every such cut the oracle covers), read both ways, the mean KL(oracle || engine) of
// each; the chunked side may be worse by at most 10% of the steps' KL plus two standard errors of the per-row
// differences (both sides round differently from the oracle: over 64 rows either one drifts by +-15%).
// Q4_VRAM_CELLS=n keeps n K/V cells in VRAM, the older ones read from pinned host memory.
//   q4prefill MODEL.gguf PROMPT.ids [N [ORACLE]]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"

namespace {

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::vector<int32_t> ids;
    for (std::string x; std::getline(f, x, ',');) ids.push_back(std::stoi(x));
    return ids;
}

std::vector<float> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const size_t n = (size_t)f.tellg() / 4;
    f.seekg(0);
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

// KL(oracle || engine) of one row over the whole vocabulary
double kl_row(const float* r, const float* a, int V) {
    const float mr = *std::max_element(r, r + V), ma = *std::max_element(a, a + V);
    double zr = 0, za = 0;
    for (int i = 0; i < V; ++i) zr += std::exp((double)r[i] - mr), za += std::exp((double)a[i] - ma);
    double kl = 0;
    for (int i = 0; i < V; ++i) {
        const double lr = r[i] - mr - std::log(zr), la = a[i] - ma - std::log(za);
        kl += std::exp(lr) * (lr - la);
    }
    return kl;
}

extern "C" cudaError_t cudaProfilerStart();
extern "C" cudaError_t cudaProfilerStop();

// the first n tokens of p (chunked or in steps), the last 16 of them by forward: their logits [16][V]
std::vector<float> last_logits(q4::Engine& e, const std::vector<int32_t>& p, size_t n, bool chunked) {
    e.reset();
    size_t i = 0;
    if (chunked)
        for (int C; (C = q4::Engine::chunk_size(n - 16 - i)) > 0; i += C) e.prefill_chunk(0, p.data() + i, C);
    for (; i + 16 < n; i += 16) e.forward_device(p.data() + i, (int)std::min<size_t>(16, n - 16 - i));
    std::vector<float> lg((size_t)16 * e.n_vocab());
    e.forward(p.data() + n - 16, 16, lg.data());
    return lg;
}

struct Result {
    std::vector<float> v;
    std::vector<int32_t> id, cont;
    double seconds;
};

// the prompt (chunked or in steps), the last row's top 32, then n greedy tokens a step at a time
Result run(q4::Engine& e, const std::vector<int32_t>& p, bool chunked, int n) {
    e.reset();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    size_t i = 0;
    if (chunked) {
        cudaProfilerStart();  // a trace's range: the timed chunked read only
        for (int C; (C = q4::Engine::chunk_size(p.size() - i)) > 0; i += C) e.prefill_chunk(0, p.data() + i, C);
        cudaDeviceSynchronize();
        cudaProfilerStop();
    }
    int last = 0;
    for (; i < p.size(); i += last) {
        last = (int)std::min<size_t>(16, p.size() - i);
        e.forward_device(p.data() + i, last);
    }
    if (last == 0) last = 16;  // the prompt ended on a chunk: its last 16 rows
    Result r;
    std::vector<float> v(16 * 32);
    std::vector<int32_t> id(16 * 32);
    e.topn(v.data(), id.data());
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r.v.assign(v.begin(), v.begin() + last * 32);
    r.id.assign(id.begin(), id.begin() + last * 32);
    int32_t next = r.id[(last - 1) * 32], a[16];
    for (int k = 0; k < n; ++k) {
        r.cont.push_back(next);
        e.forward_device(&next, 1);
        e.argmax(a);
        next = a[0];
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: q4prefill MODEL.gguf PROMPT.ids [N]\n");
        return 2;
    }
    const auto p = read_ids(argv[2]);
    const int n = argc > 3 ? std::atoi(argv[3]) : 32;
    q4::EngineOptions o;
    o.gguf = argv[1];
    o.max_ctx = ((int)p.size() + n + 64 + 63) / 64 * 64;
    if (const char* v = std::getenv("Q4_VRAM_CELLS")) o.vram_cells = std::atoi(v);
    q4::Engine e(o);
    run(e, p, true, 1);  // warm-up: graphs captured
    run(e, p, false, 1);
    const Result s = run(e, p, false, n), c0 = run(e, p, true, n);
    Result c = c0;
    const int rows = (int)s.v.size() / 32;
    if (std::getenv("Q4_PERTURB")) c.v[(rows - 1) * 32] -= 5.0f;
    // KL(steps || chunks) on the steps' top 32 of each row: the chunks' logit for each of those tokens (its 32nd best
    // where the token is not in its top 32)
    double kl = 0;
    int agree = 0;
    for (int r = 0; r < rows; ++r) {
        const float* sv = &s.v[r * 32];
        const float* cv = &c.v[r * 32];
        const int32_t* si = &s.id[r * 32];
        const int32_t* ci = &c.id[r * 32];
        std::vector<double> ps(32), pc(32);
        for (int k = 0; k < 32; ++k) {
            ps[k] = sv[k];
            pc[k] = cv[31];
            for (int j = 0; j < 32; ++j)
                if (ci[j] == si[k]) pc[k] = cv[j];
        }
        auto norm = [](std::vector<double>& x) {
            const double m = *std::max_element(x.begin(), x.end());
            double z = 0;
            for (double& v : x) z += (v = std::exp(v - m));
            for (double& v : x) v /= z;
        };
        norm(ps);
        norm(pc);
        for (int k = 0; k < 32; ++k) kl += ps[k] * std::log(ps[k] / pc[k]);
        agree += ci[0] == si[0];
    }
    kl /= rows;
    int same = 0;
    while (same < n && c.cont[same] == s.cont[same]) ++same;
    std::string sizes;
    for (size_t i = 0, C; (C = q4::Engine::chunk_size(p.size() - i)) > 0; i += C) sizes += " " + std::to_string(C);
    std::printf("prompt %zu tokens (chunks:%s)\n", p.size(), sizes.c_str());
    std::printf("in steps: %.0f tok/s; chunked: %.0f tok/s (%.2fx)\n", p.size() / s.seconds, p.size() / c.seconds,
                s.seconds / c.seconds);
    std::printf(
        "last %d rows: mean KL(steps || chunks) %.2e, argmax %d of %d equal; greedy continuation: %d of %d the "
        "same\n",
        rows, kl, agree, rows, same, n);
    bool ok = agree >= rows - 1;
    if (argc > 4) {
        const std::vector<float> ol = load(std::string(argv[4]) + "/logits.f32");
        const int from = std::getenv("Q4_ORACLE_FROM") ? std::atoi(std::getenv("Q4_ORACLE_FROM")) : 0, V = e.n_vocab();
        std::vector<double> ks, kc;
        for (int nc = (int)((p.size() - 16) / q4::Engine::kChunk); nc >= 1; --nc)
            for (size_t tail = 16; tail < (size_t)q4::Engine::kChunk; tail += 128) {
                const size_t len = (size_t)nc * q4::Engine::kChunk + tail;
                if (len > p.size() || (int)len - 16 < from || ol.size() < (len - from) * (size_t)V) continue;
                const std::vector<float> ls = last_logits(e, p, len, false), lc0 = last_logits(e, p, len, true);
                std::vector<float> lc = lc0;
                if (std::getenv("Q4_PERTURB"))
                    for (size_t i = 0; i < lc.size(); ++i) lc[i] += 3.0f * std::sin(0.37f * (float)(i % V));
                for (int t = 0; t < 16; ++t) {
                    const float* r = ol.data() + (len - 16 + t - from) * V;
                    ks.push_back(kl_row(r, ls.data() + (size_t)t * V, V));
                    kc.push_back(kl_row(r, lc.data() + (size_t)t * V, V));
                }
            }
        const size_t m = ks.size();
        if (m < 2) {
            std::printf("no oracle rows for the cuts\nFAIL\n");
            return 1;
        }
        double ms = 0, mc = 0, var = 0;
        for (size_t i = 0; i < m; ++i) ms += ks[i] / m, mc += kc[i] / m;
        for (size_t i = 0; i < m; ++i) var += (kc[i] - ks[i] - (mc - ms)) * (kc[i] - ks[i] - (mc - ms)) / (m - 1);
        const double se = std::sqrt(var / m);
        std::printf(
            "against the oracle, %zu rows: mean KL(oracle || steps) %.5f, KL(oracle || chunks) %.5f (%+.1f%%, standard "
            "error %.1f%%)\n",
            m, ms, mc, 100 * (mc / ms - 1), 100 * se / ms);
        ok = ok && mc <= 1.1 * ms + 2 * se;
    } else {
        ok = ok && kl <= 5e-3;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
