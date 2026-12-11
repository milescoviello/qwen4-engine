// q4draft: the drafter's context update and block against a double-precision reference of the same math, on random
// taps; its sampled drafts against the distributions it reports; then its speed.
//   q4draft PACK MODEL.gguf VOCAB
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "df2.hpp"
#include "df2pack.hpp"
#include "gguf.hpp"
#include "quant.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

namespace {

constexpr int N = 2048, L = 5, NH = 16, NKV = 2, HD = 128, FF = 6144, WIN = 2048, NG = N / 16, RANK = 256, TOPK = 16;
constexpr int B = q4::Drafter::kBlock, ND = q4::Drafter::kDrafts;
constexpr double EPS = 1e-6, THETA = 1e7;
using Vec = std::vector<double>;

struct Ref {
    const q4::Df2Pack& pk;
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(pk.data(pk.need(name))); }
    // y[r][o] = W[o] . x[r] for a Q8_0 matrix, rows of x of length K
    std::vector<Vec> mm(const std::string& name, const std::vector<Vec>& x) const {
        const q4::Df2Tensor& t = pk.need(name);
        const uint64_t rb = (uint64_t)t.cols / 32 * 34;
        std::vector<Vec> y(x.size(), Vec(t.rows));
        std::vector<double> w(t.cols);
        for (int64_t o = 0; o < t.rows; ++o) {
            for (int64_t i = 0; i < t.cols; ++i) w[i] = q4::q4_elem(q4::T_Q8_0, pk.data(t) + o * rb, i);
            for (size_t r = 0; r < x.size(); ++r) {
                double a = 0.0;
                for (int64_t i = 0; i < t.cols; ++i) a += w[i] * x[r][i];
                y[r][o] = a;
            }
        }
        return y;
    }
    Vec rms(const Vec& x, const float* g, int n) const {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const double r = 1.0 / std::sqrt(ss / n + EPS);
        Vec y(n);
        for (int i = 0; i < n; ++i) y[i] = x[i] * r * g[i];
        return y;
    }
    void norm_rope(double* x, const float* g, int pos) const {
        double ss = 0.0;
        for (int d = 0; d < HD; ++d) ss += x[d] * x[d];
        const double r = 1.0 / std::sqrt(ss / HD + EPS);
        double y[HD];
        for (int d = 0; d < HD; ++d) y[d] = x[d] * r * g[d];
        for (int i = 0; i < 64; ++i) {
            const double a = pos * std::pow(THETA, -2.0 * i / HD), c = std::cos(a), s = std::sin(a);
            x[i] = y[i] * c - y[i + 64] * s;
            x[i + 64] = y[i + 64] * c + y[i] * s;
        }
    }
    std::vector<Vec> conv(const std::vector<Vec>& x, const std::vector<Vec>& dyn, int off, const float* base) const {
        std::vector<Vec> out(B, Vec(N, 0.0));
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < N; ++c)
                for (int o = 0; o < 2; ++o)
                    if (b - o >= 0) out[b][c] += (base[o * N + c] + dyn[b][off + o * NG + c / 16]) * x[b - o][c];
        return out;
    }
};

double rel(const std::vector<float>& a, const std::vector<double>& r) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - r[i]) * (a[i] - r[i]);
        den += r[i] * r[i];
    }
    return std::sqrt(num / den);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: q4draft PACK MODEL.gguf VOCAB\n");
        return 2;
    }
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    q4::Df2Pack pk(argv[1]);
    q4::GgufFile f(argv[2]);
    const q4::TensorInfo& et = f.need("token_embd.weight");
    const uint64_t erb = et.bytes / et.shape[1];
    uint8_t* embd;
    CK(cudaMalloc(&embd, et.bytes));
    CK(cudaMemcpy(embd, f.data(et), et.bytes, cudaMemcpyHostToDevice));
    q4::Drafter dr(argv[1], q4::DrafterTarget{embd, (int)et.type, erb, &f, argv[3]}, q4::Drafter::kMaxSessions);
    const int nctx = 24, anchor = 1000, s = nctx;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> taps((size_t)nctx * 5 * N);
    for (auto& v : taps) v = nd(rng);
    float* dtaps;
    CK(cudaMalloc(&dtaps, taps.size() * 4));
    CK(cudaMemcpy(dtaps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice));
    for (int r = 0; r < nctx; r += 16) dr.context(dtaps + (size_t)r * 5 * N, std::min(16, nctx - r), r, nullptr);
    std::vector<float> fn((size_t)B * N), probs(ND);
    std::vector<int32_t> drafts(ND);
    dr.draft(anchor, s);
    dr.read(drafts.data(), probs.data());
    CK(cudaMemcpy(fn.data(), dr.final_rows(), fn.size() * 4, cudaMemcpyDeviceToHost));
    if (perturb)  // a whole final row negated: far past the bound however close the rest is
        for (int i = N; i < 2 * N; ++i) fn[i] = -fn[i];

    // the reference: context K/V, then the block
    const Ref R{pk};
    std::vector<Vec> tx(nctx, Vec(5 * N));
    for (int r = 0; r < nctx; ++r)
        for (int i = 0; i < 5 * N; ++i) tx[r][i] = taps[(size_t)r * 5 * N + i];
    std::vector<Vec> cx = R.mm("fc.weight", tx);
    for (auto& v : cx) v = R.rms(v, R.f32("hidden_norm.weight"), N);
    std::vector<std::vector<Vec>> K(L), V(L);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        K[l] = R.mm(p + "self_attn.k_proj.weight", cx);
        V[l] = R.mm(p + "self_attn.v_proj.weight", cx);
        for (int r = 0; r < nctx; ++r)
            for (int h = 0; h < NKV; ++h) R.norm_rope(&K[l][r][h * HD], R.f32(p + "self_attn.k_norm.weight"), r);
    }
    std::vector<Vec> h(B, Vec(N));
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < N; ++i)
            h[b][i] =
                q4::q4_elem((int)et.type, f.data(et) + (uint64_t)(b == 0 ? anchor : pk.cfg_int("mask_token")) * erb, i);
    std::vector<Vec> xn(B);
    for (int b = 0; b < B; ++b) xn[b] = R.rms(h[b], R.f32("layers.0.input_layernorm.weight"), N);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const float* abase = R.f32(p + "attention_conv.base_kernel");
        const float* mbase = R.f32(p + "mlp_conv.base_kernel");
        std::vector<Vec> dyn = R.mm(p + "attention_conv.kernel_projection.weight", xn);
        std::vector<Vec> xc = R.conv(xn, dyn, 0, abase);
        std::vector<Vec> q = R.mm(p + "self_attn.q_proj.weight", xc), k = R.mm(p + "self_attn.k_proj.weight", xc),
                         v = R.mm(p + "self_attn.v_proj.weight", xc);
        for (int b = 0; b < B; ++b) {
            for (int hh = 0; hh < NH; ++hh) R.norm_rope(&q[b][hh * HD], R.f32(p + "self_attn.q_norm.weight"), s + b);
            for (int hh = 0; hh < NKV; ++hh) R.norm_rope(&k[b][hh * HD], R.f32(p + "self_attn.k_norm.weight"), s + b);
        }
        std::vector<Vec> att(B, Vec(NH * HD, 0.0));
        for (int b = 0; b < B; ++b)
            for (int hh = 0; hh < NH; ++hh) {
                const int kvh = hh / (NH / NKV);
                std::vector<double> sc;
                std::vector<const double*> vs;
                for (int ps = std::max(0, s + b - WIN + 1); ps < s; ++ps) {
                    double a = 0;
                    for (int d = 0; d < HD; ++d) a += q[b][hh * HD + d] * K[l][ps][kvh * HD + d];
                    sc.push_back(a / std::sqrt((double)HD));
                    vs.push_back(&V[l][ps][kvh * HD]);
                }
                for (int j = 0; j < B; ++j) {
                    double a = 0;
                    for (int d = 0; d < HD; ++d) a += q[b][hh * HD + d] * k[j][kvh * HD + d];
                    sc.push_back(a / std::sqrt((double)HD));
                    vs.push_back(&v[j][kvh * HD]);
                }
                const double m = *std::max_element(sc.begin(), sc.end());
                double z = 0;
                for (auto& x : sc) z += (x = std::exp(x - m));
                for (size_t j = 0; j < sc.size(); ++j)
                    for (int d = 0; d < HD; ++d) att[b][hh * HD + d] += sc[j] / z * vs[j][d];
            }
        std::vector<Vec> o = R.mm(p + "self_attn.o_proj.weight", att);
        std::vector<Vec> co = R.conv(o, dyn, 2 * NG, abase + 2 * N);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < N; ++i) h[b][i] += co[b][i];
            xn[b] = R.rms(h[b], R.f32(p + "post_attention_layernorm.weight"), N);
        }
        dyn = R.mm(p + "mlp_conv.kernel_projection.weight", xn);
        xc = R.conv(xn, dyn, 0, mbase);
        std::vector<Vec> g = R.mm(p + "mlp.gate_proj.weight", xc), u = R.mm(p + "mlp.up_proj.weight", xc);
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < FF; ++i) g[b][i] = g[b][i] / (1.0 + std::exp(-g[b][i])) * u[b][i];
        std::vector<Vec> mo = R.mm(p + "mlp.down_proj.weight", g);
        std::vector<Vec> cm = R.conv(mo, dyn, 2 * NG, mbase + 2 * N);
        const float* next =
            l + 1 < L ? R.f32("layers." + std::to_string(l + 1) + ".input_layernorm.weight") : R.f32("norm.weight");
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < N; ++i) h[b][i] += cm[b][i];
            xn[b] = R.rms(h[b], next, N);
        }
    }
    std::vector<double> fr((size_t)B * N);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < N; ++i) fr[(size_t)b * N + i] = xn[b][i];
    const double rel_fn = rel(fn, fr);

    // the head and the selector: the GPU's 16 candidates per draft row against the reference's logits for them, a
    // sample of the draft vocabulary that must not beat the 16th, the selector projection, and the walk
    std::vector<Vec> rows(ND);
    for (int b = 0; b < ND; ++b) rows[b] = xn[b + 1];
    const std::vector<Vec> hs = R.mm("candidate_selector.hidden_projection.weight", rows);
    std::vector<float> topv(ND * TOPK), hsel(ND * RANK);
    std::vector<int32_t> topt(ND * TOPK);
    CK(cudaMemcpy(topv.data(), dr.candidate_logits(), topv.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(topt.data(), dr.candidate_tokens(), topt.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hsel.data(), dr.selector_rows(), hsel.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<double> hsr;
    for (const auto& v : hs) hsr.insert(hsr.end(), v.begin(), v.end());
    const double rel_hs = rel(hsel, hsr);
    const q4::TensorInfo& ht = f.need("output.weight");
    const uint64_t hrb = (uint64_t)N / 256 * 210;
    auto logit = [&](int tok, const Vec& x) {
        double a = 0.0;
        for (int e = 0; e < N; ++e) a += q4::q4_elem(q4::T_Q6_K, f.data(ht) + (uint64_t)tok * hrb, e) * x[e];
        return a;
    };
    std::vector<int32_t> vocab;
    {
        std::FILE* vf = std::fopen(argv[3], "rb");
        int32_t id;
        while (vf != nullptr && std::fread(&id, 4, 1, vf) == 1) vocab.push_back(id);
        if (vf != nullptr) std::fclose(vf);
    }
    const q4::Df2Tensor& pc = pk.need("candidate_selector.predecessor_codebook");
    const q4::Df2Tensor& sc = pk.need("candidate_selector.successor_codebook");
    auto bf = [](const uint8_t* p, int64_t i) {
        const uint32_t u = (uint32_t)reinterpret_cast<const uint16_t*>(p)[i] << 16;
        float x;
        std::memcpy(&x, &u, 4);
        return (double)x;
    };
    double worst_cand = 0.0;
    int beaten = 0, walk_diff = 0, prev = anchor;
    std::uniform_int_distribution<size_t> pick(0, vocab.size() - 1);
    std::printf("row  draft   prob  ref-draft\n");
    for (int i = 0; i < ND; ++i) {
        double best = -1e300;
        int bt = -1;
        for (int j = 0; j < TOPK; ++j) {
            const int tok = topt[i * TOPK + j];
            const double lg = logit(tok, rows[i]);
            worst_cand = std::max(worst_cand, std::fabs(lg - topv[i * TOPK + j]) / (std::fabs(lg) + 1.0));
            double a = 0.0;
            for (int e = 0; e < RANK; ++e)
                a += bf(pk.data(sc), (int64_t)tok * RANK + e) * bf(pk.data(pc), (int64_t)prev * RANK + e) * hs[i][e];
            if (lg + a > best) {
                best = lg + a;
                bt = tok;
            }
        }
        for (int k = 0; k < 4096; ++k) {
            const int tok = vocab[pick(rng)];
            if (std::find(topt.begin() + i * TOPK, topt.begin() + (i + 1) * TOPK, tok) != topt.begin() + (i + 1) * TOPK)
                continue;
            beaten += logit(tok, rows[i]) > topv[i * TOPK + TOPK - 1] + 1e-3;
        }
        walk_diff += bt != drafts[i];
        std::printf("%3d %7d %6.3f %9d\n", i, drafts[i], probs[i], bt);
        prev = drafts[i];
    }
    std::printf(
        "final rows rel err %.2e, selector rows %.2e, candidate logits worst %.2e, sample tokens above the 16th "
        "%d, walk choices that differ %d\n",
        rel_fn, rel_hs, worst_cand, beaten, walk_diff);
    // the final rows carry five layers of int8 activation rounding, which grows with the target's embedding rows
    // (1e-2); what decides the drafts (candidate logits, the samples, the walk) keeps the tight bound
    // sampled drafts: row 0's q (the anchor's, the same every draw) must be what its draws follow, every row's q a
    // distribution holding its draft, and the greedy walk beside them the greedy drafts
    const int NS = 4000;
    std::vector<long> seen(TOPK);
    int bad_q = 0, walk_moved = 0;
    double qsum_err = 0.0;
    q4::DraftQ q0{};
    for (int k = 0; k < NS; ++k) {
        const int slot0 = 0, an = anchor, at0 = s;
        const q4::DraftSampling ds{1.0f, 0.95f, TOPK, (uint32_t)(2 * k + 1)};
        dr.draft_batch(&slot0, &an, &at0, 1, &ds);
        std::vector<int32_t> sd(ND);
        std::vector<float> sp(ND);
        q4::DraftQ q{};
        dr.read(sd.data(), sp.data(), 0, &q);
        if (k == 0) q0 = q;
        for (int j = 0; j < TOPK; ++j) {
            bad_q += q.tok[0][j] != q0.tok[0][j] || q.q[0][j] != q0.q[0][j];
            seen[j] += q.tok[0][j] == sd[0];
        }
        for (int i = 0; i < ND; ++i) {
            double sum = 0.0, of = -1.0;
            for (int j = 0; j < TOPK; ++j) {
                sum += q.q[i][j];
                if (q.tok[i][j] == sd[i]) of = q.q[i][j];
            }
            qsum_err = std::max(qsum_err, std::fabs(sum - 1.0));
            bad_q += of <= 0.0 || of != q.of[i];
            walk_moved += q.best[i] != drafts[i] || q.best_p[i] != probs[i];
        }
    }
    double chi = 0.0;
    int df = -1;
    for (int j = 0; j < TOPK; ++j)
        if (q0.q[0][j] > 0.0f) {
            const double e = q0.q[0][j] * NS;
            chi += (seen[j] - e) * (seen[j] - e) / e;
            ++df;
        } else {
            bad_q += seen[j] != 0;
        }
    const double chi_bound = std::max(df, 1) + 6.0 * std::sqrt(2.0 * std::max(df, 1));
    std::printf(
        "sampled drafts (%d draws, temperature 1, top-p 0.95): row 0 chi2 %.1f over %d candidates (bound %.1f), q "
        "sums off by %.1e, bad q %d, greedy walk off %d\n",
        NS, chi, df + 1, chi_bound, qsum_err, bad_q, walk_moved);
    const bool ok = std::isfinite(rel_fn) && rel_fn <= 1e-2 && rel_hs <= 5e-3 && worst_cand <= 5e-3 && beaten == 0 &&
                    walk_diff == 0 && chi < chi_bound && qsum_err < 1e-4 && bad_q == 0 && walk_moved == 0;
    // the drafter runs its own graphs: 20 of each back to back, host-timed to the end of the last
    auto time_us = [&](auto f) {
        std::vector<int32_t> td(ND);
        std::vector<float> tp(ND);
        f();
        dr.read(td.data(), tp.data());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) f();
        dr.read(td.data(), tp.data());
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
    };
    const double ctx_us = time_us([&] { dr.context(dtaps, 4, nctx, nullptr); });
    const double gb = dr.draft_bytes() / 1e9;
    auto rate = [&](double us) { return gb / (us * 1e-6); };
    const double draft_us = time_us([&] { dr.draft(anchor, s); });
    // every session's block in one draft (sessions 1.. on empty rings)
    const int slots[4] = {0, 1, 2, 3}, anchors[4] = {anchor, anchor, anchor, anchor}, at[4] = {s, s, s, s};
    const double draft4_us = time_us([&] { dr.draft_batch(slots, anchors, at, 4); });
    std::printf(
        "context of 4 rows %.1f us; draft of one block %.1f us (%.1f GB/s, %.1f%% of 862), of four %.1f us "
        "(%.1f GB/s, %.1f%%); %.3f GB of weights (graphs, back to back)\n",
        ctx_us, draft_us, rate(draft_us), 100 * rate(draft_us) / 862, draft4_us, rate(draft4_us),
        100 * rate(draft4_us) / 862, gb);
    // the same at a full window: context rows up to position 2047, the block after them
    for (int r = nctx; r < 2047; r += 16) dr.context(dtaps, std::min(16, 2047 - r), r, nullptr);
    const double long_us = time_us([&] { dr.draft(anchor, 2047); });
    std::printf("draft after 2047 context rows %.1f us (%.1f GB/s, %.1f%% of 862)\n", long_us, rate(long_us),
                100 * rate(long_us) / 862);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
