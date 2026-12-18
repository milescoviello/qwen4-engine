// q4sample: drafted tokens must follow the target's distribution p exactly. For pairs of a target p and a drafter q
// (near, far, partly outside p, p a single token), draws a draft from q (or fixes it), verifies it, and compares the
// tokens out with p by a chi-square test; Q4_PERTURB verifies with a q other than the one drawn from, which must fail.
// The loop guard must cut a candidate that goes on into a cycle's third turn, a run, or an earlier reply's reasoning,
// and leave one that says a phrase, a stretch or a block again (once more, or straight after itself); it must drop a
// filler word past two in the reply's last 64 reasoning tokens; min-p must cut a candidate under its floor and keep
// the rest's ratios; Q4_PERTURB skips all three, which must fail.
//   q4sample
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sample.hpp"

namespace {

constexpr int NQ = 16, TRIALS = 2000000;

// the chi-square statistic of counts against p, over p's support, and its degrees of freedom
bool fits(const q4::Dist& p, const std::vector<long>& count, const char* what) {
    double chi = 0.0;
    for (size_t j = 0; j < p.ids.size(); ++j) {
        const double e = p.p[j] * TRIALS;
        chi += (count[j] - e) * (count[j] - e) / e;
    }
    long outside = count.back();
    const double df = std::max<double>(1.0, (double)p.ids.size() - 1.0), bound = df + 6.0 * std::sqrt(2.0 * df);
    const bool ok = outside == 0 && chi < bound;
    std::printf("%-28s chi2 %8.1f (df %2.0f, bound %5.1f) outside %ld  %s\n", what, chi, df, bound, outside,
                ok ? "ok" : "FAIL");
    return ok;
}

std::vector<long> tally(const q4::Dist& p, int32_t t, std::vector<long> c) {
    size_t j = 0;
    while (j < p.ids.size() && p.ids[j] != t) ++j;
    ++c[j];
    return c;
}

// the loop guard: after a text, the model nearly sure (99%) of the token that goes on with what the text repeats,
// a second token far behind; under the guard (before the top-p cut, which alone would leave the first) the second
bool loop_guard(bool perturb) {
    const auto after = [&](const std::vector<int32_t>& text, int32_t on) {
        const float v[3] = {10.0f, 5.5f, 1.0f};
        const int32_t id[3] = {on, 999, 998};
        const q4::Dist d = q4::top_dist(v, id, 3, 1.0f, 20, 0.95f, 0.0f, perturb ? nullptr : &text, -1);
        return d.of(on);
    };
    std::vector<int32_t> cycle, phrase, run(40, 5), again, twice, listed;
    for (int k = 0; k < 2 * 20 + 15; ++k) cycle.push_back(10 + k % 20);  // a 20-token cycle, twice and 15 on
    for (int k = 0; k < 40; ++k) phrase.push_back(k < 6 || k >= 34 ? 50 + k % 6 : 200 + k);  // a 6-token phrase again
    // a 20-token stretch said again after 30 other tokens, and straight after itself (a line checked, code rewritten)
    for (int k = 0; k < 20 + 30 + 15; ++k) again.push_back(k < 20 ? 100 + k : k < 50 ? 600 + k : 100 + k - 50);
    for (int k = 0; k < 20 + 15; ++k) twice.push_back(100 + k % 20);
    // a listed line said twice (the text has it twice), then the next line, which starts the same way
    for (int k = 0; k < 20 + 20 + 4; ++k) listed.push_back(100 + k % 20);
    const double pc = after(cycle, 25), pp = after(phrase, 50), pr = after(run, 5), pg = after(again, 115),
                 pt = after(twice, 115), pl = after(listed, 104);
    // an earlier reply's reasoning copied: in the history <think> A </think>, tool output O, <think>, then the reply
    // goes on with A's first 20 tokens; a reply quoting 20 tokens of O is not held back
    constexpr int32_t B = 900, E = 901;
    std::vector<int32_t> h = {B};
    for (int k = 0; k < 40; ++k) h.push_back(300 + k);
    h.push_back(E);
    for (int k = 0; k < 40; ++k) h.push_back(400 + k);
    h.push_back(B);
    const size_t from = h.size();
    std::vector<int32_t> copied = h, quoted = h;
    for (int k = 0; k < 20; ++k) copied.push_back(300 + k), quoted.push_back(400 + k);
    const double pa = after(q4::loop_text(copied, from, B, E), 320), po = after(q4::loop_text(quoted, from, B, E), 420);
    const bool ok =
        pc < 0.005 && pp == 1.0 && pr < 0.005 && pa < 0.005 && po == 1.0 && pg == 1.0 && pt == 1.0 && pl == 1.0;
    std::printf(
        "%-28s cycle %.2e, phrase %.3f, run %.2e, earlier reasoning %.2e, tool output %.3f, stretch again %.3f, "
        "twice %.3f, a line twice and the next %.3f  %s\n",
        "loop guard", pc, pp, pr, pa, po, pg, pt, pl, ok ? "ok" : "FAIL");
    return ok;
}

// a stuck reasoning ends: 400 tokens cycling through a few short sentences in a varying order close the reasoning at
// once; a healthy one (300 different tokens), code-like text (60 different tokens over and over), working with numbers
// (14 different tokens, few phrases again), a table (few tokens, its phrases again, each line new) and a stuck earlier
// reply's reasoning followed by a short healthy reply do not
bool loop_close(bool perturb) {
    constexpr int32_t E = 901, NL = 1;  // NL ends a line or a sentence
    std::vector<uint8_t> brk(4000, 0);
    brk[NL] = 1;
    const auto closes = [&](const std::vector<int32_t>& text) {
        const float v[2] = {10.0f, 1.0f};
        const int32_t id[2] = {500, 501};
        const bool stuck = !perturb && q4::loop_stuck(text, brk);
        return q4::top_dist(v, id, 2, 1.0f, 20, 0.95f, 0.0f, &text, stuck ? E : -1).of(E) == 1.0;
    };
    q4::Rng r;
    r.seed(7);
    std::vector<int32_t> stuck, healthy, code, numbers, table, earlier;
    const std::vector<std::vector<int32_t>> phrases = {
        {10, 11, 12, 13, NL}, {14, 11, 12, 15, 16, NL}, {17, 18, 12, 13, 19, NL}};
    while (stuck.size() < 400) {
        const auto& p = phrases[(size_t)(r.uniform() * 3)];
        stuck.insert(stuck.end(), p.begin(), p.end());
    }
    for (int k = 0; k < 400; ++k) {
        healthy.push_back(1000 + (int32_t)(r.uniform() * 300));
        code.push_back(2000 + (int32_t)(r.uniform() * 60));
        numbers.push_back(3000 + (int32_t)(r.uniform() * 14));
    }
    // a table: "k=<counter>: <value> sq <value>, mu=<sign> -> <value>" a line, the counter going up, few values
    for (int k = 10; table.size() < 400; ++k) {
        const int32_t v = 3000 + (int32_t)(r.uniform() * 3);
        const std::vector<int32_t> line = {20, 3000 + k / 10, 3000 + k % 10, 21, v, 22, v, 23, 24, 25, v, NL};
        table.insert(table.end(), line.begin(), line.end());
    }
    earlier = stuck;
    earlier.push_back(-1);
    earlier.insert(earlier.end(), healthy.begin(), healthy.begin() + 200);
    const bool s = closes(stuck), h = closes(healthy), c = closes(code), m = closes(numbers), t = closes(table),
               e = closes(earlier);
    const bool ok = s && !h && !c && !m && !t && !e;
    std::printf("%-28s stuck %d, healthy %d, code %d, numbers %d, table %d, after an earlier stuck reply %d  %s\n",
                "loop close", s, h, c, m, t, e, ok ? "ok" : "FAIL");
    return ok;
}

// a filler spiral is capped: with four filler tokens in the reply's last 64, a fifth is no candidate; three there (as
// sound reasoning has at most), or an earlier reply's (before its seal), leave it be; with only filler candidates, they
// stay
bool filler_cap(bool perturb) {
    const int32_t F[2] = {700, 701};
    const auto dist = [&](const std::vector<int32_t>& text, const int32_t* ids) {
        const float v[2] = {10.0f, 1.0f};
        const bool full = !perturb && q4::filler_full(text, F, 2);
        return q4::top_dist(v, ids, 2, 1.0f, 20, 0.95f, 0.0f, &text, -1, full ? F : nullptr, full ? 2 : 0);
    };
    std::vector<int32_t> spiral, once;
    for (int k = 0; k < 100; ++k) spiral.push_back(1000 + k), once.push_back(1000 + k);
    spiral[90] = 700, spiral[80] = 701, spiral[70] = 700, spiral[60] = 701;  // four in the last 64
    once[90] = 700, once[80] = 701, once[70] = 700, once[20] = 701;          // three in the last 64
    std::vector<int32_t> earlier = spiral;
    earlier.push_back(-1);
    for (int k = 0; k < 30; ++k) earlier.push_back(2000 + k);
    const int32_t mixed[2] = {700, 500}, only[2] = {700, 701};
    const double ps = dist(spiral, mixed).of(700), po = dist(once, mixed).of(700), pe = dist(earlier, mixed).of(700);
    const double pf = dist(spiral, only).of(700) + dist(spiral, only).of(701);
    const bool ok = ps == 0.0 && po > 0.9 && pe > 0.9 && pf > 0.99;
    std::printf("%-28s spiral %.3f, three %.3f, earlier reply %.3f, only filler %.3f  %s\n", "filler cap", ps, po, pe,
                pf, ok ? "ok" : "FAIL");
    return ok;
}

// min-p: with probabilities 0.6, 0.3, 0.098, 0.002 and min_p 0.005 (a floor of 0.003), the last is no candidate and the
// rest keep their ratios; min_p 0 leaves all four; Q4_PERTURB drops the floor, which must fail
bool min_p_cut(bool perturb) {
    const double pr[4] = {0.6, 0.3, 0.098, 0.002};
    float v[4];
    const int32_t id[4] = {10, 11, 12, 13};
    for (int j = 0; j < 4; ++j) v[j] = (float)std::log(pr[j]);
    const q4::Dist cut = q4::top_dist(v, id, 4, 1.0f, 20, 1.0f, perturb ? 0.0f : 0.005f, nullptr, -1);
    const q4::Dist all = q4::top_dist(v, id, 4, 1.0f, 20, 1.0f, 0.0f, nullptr, -1);
    const double rest = pr[0] + pr[1] + pr[2];
    const bool ok = cut.ids.size() == 3 && cut.of(13) == 0.0 && std::fabs(cut.of(10) - pr[0] / rest) < 1e-6 &&
                    std::fabs(cut.of(12) - pr[2] / rest) < 1e-6 && all.ids.size() == 4 &&
                    std::fabs(all.of(13) - pr[3]) < 1e-6;
    std::printf("%-28s cut to %zu, %.4f on the last uncut  %s\n", "min-p", cut.ids.size(), all.of(13),
                ok ? "ok" : "FAIL");
    return ok;
}

}  // namespace

// a drafted round ends at a kept stop token, which becomes the pending token (nothing after it read): the rounds of a
// fixed verifier, with Q4_PERTURB the stop tokens not passed (it fails)
static bool round_stops(bool perturb) {
    const int32_t t[4] = {5, 6, 7, 8};
    struct Case {
        int32_t stop;
        int reject;  // the draft index rejected (drawn as 9), -1 none
        int n;
        int32_t out[4];
    };
    const Case cases[] = {
        {7, -1, 2, {6, 7}}, {99, -1, 4, {6, 7, 8, 42}}, {99, 1, 2, {6, 9}}, {6, -1, 1, {6}}, {8, 1, 2, {6, 9}}};
    int bad = 0;
    for (const Case& c : cases) {
        int32_t out[4] = {};
        const int n = q4::settle_round(
            t, 4, &c.stop, perturb ? 0 : 1, [&](int i) { return i == c.reject ? 9 : -1; }, [] { return 42; }, out);
        bad += n != c.n || !std::equal(out, out + n, c.out);
    }
    std::printf("%-28s %d of %d rounds wrong\n", "rounds end at a stop", bad, int(sizeof cases / sizeof cases[0]));
    return bad == 0;
}

int main() {
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    q4::Rng r;
    r.seed(7);
    int failures = 0;
    struct Case {
        const char* name;
        double p_spread, q_spread;
        int q_shift, q_step;  // q's c-th likeliest candidate is p's (q_shift + c * q_step) % 16-th
        int np;
    };
    const Case cases[] = {{"q near p", 0.6, 0.55, 0, 1, 20},
                          {"q far from p", 0.9, 0.2, 3, 7, 20},
                          {"q partly outside p", 0.7, 0.6, 2, 1, 14},
                          {"p one token", 1.0, 0.4, 0, 1, 1}};
    for (const Case& cs : cases) {
        q4::Dist p;
        double z = 0.0;
        for (int j = 0; j < cs.np; ++j) {
            p.ids.push_back(100 + j);
            p.p.push_back(std::pow(cs.p_spread, j));
            z += p.p.back();
        }
        for (auto& v : p.p) v /= z;
        int32_t qt[NQ];
        float qp[NQ], qw[NQ];
        double zq = 0.0;
        for (int c = 0; c < NQ; ++c) {
            qt[c] = 100 + cs.q_shift + (c * cs.q_step) % NQ;
            qp[c] = (float)std::pow(cs.q_spread, c);
            zq += qp[c];
        }
        for (int c = 0; c < NQ; ++c) qp[c] = (float)(qp[c] / zq), qw[c] = perturb ? 1.0f / NQ : qp[c];
        std::vector<long> drawn(p.ids.size() + 1), fixed(p.ids.size() + 1);
        long kept = 0;
        for (int t = 0; t < TRIALS; ++t) {
            double u = r.uniform();
            int c = 0;
            while (c < NQ - 1 && (u -= qp[c]) >= 0.0) ++c;
            const int32_t d = qt[c], o = q4::verify_drawn(p, qt, qw, NQ, d, qw[c], r);
            kept += o < 0;
            drawn = tally(p, o < 0 ? d : o, std::move(drawn));
            const int32_t f = q4::verify_fixed(p, qt[0], r);
            fixed = tally(p, f < 0 ? (perturb ? p.ids.back() : qt[0]) : f, std::move(fixed));
        }
        double tv = 0.0;
        for (int c = 0; c < NQ; ++c) tv += std::max(0.0, (double)qp[c] - p.of(qt[c]));
        char what[64];
        std::snprintf(what, sizeof what, "%s, drawn", cs.name);
        failures += !fits(p, drawn, what);
        std::printf("%-28s kept %.4f, 1 - TV(p, q) %.4f\n", "", (double)kept / TRIALS, 1.0 - tv);
        std::snprintf(what, sizeof what, "%s, fixed", cs.name);
        failures += !fits(p, fixed, what);
    }
    failures += !loop_guard(perturb);
    failures += !loop_close(perturb);
    failures += !filler_cap(perturb);
    failures += !round_stops(perturb);
    failures += !min_p_cut(perturb);
    std::printf("%s\n", failures ? "FAIL" : "pass");
    return failures != 0;
}
