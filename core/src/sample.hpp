// Token choice for drafted rounds. A fixed draft d (greedy, or copied from context) is kept with p(d), and a rejection
// is drawn from p without d. A draft drawn from the drafter's distribution q is kept with min(1, p(d) / q(d)), and a
// rejection is drawn from max(0, p - q) (speculative sampling). Either way each token follows p exactly.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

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

// a draw from d, optionally without token `without`
inline int32_t draw(const Dist& d, Rng& r, int32_t without = -1) {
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

// The loop guard on a reply's reasoning (DRY-style): the logit of a candidate that would make the text's end repeat an
// earlier stretch of it, already kLoopFree tokens or more long, drops by 0.8 1.75^(len - kLoopFree), before the top-k
// and top-p cut (a loop the model is sure of leaves no other candidate after the cut), when the stretch is in an
// earlier reply's reasoning (an agent that copies its last turn's reasoning runs the same command over and over) or
// when the reply has said it twice in a row and kLoopFree tokens of a third (a cycle, or a run of one token).
// Said once more, a line, a number or a block of code passes: on hard math, code and long-context questions sound
// reasoning restates what it checks, a third of real agent reasoning blocks hold such a repeat, and holding them back
// cost answers.
constexpr int kLoopFree = 12, kLoopMax = 64;
constexpr size_t kLoopWindow = 8192;  // the reasoning's last tokens the guard looks back over
// the reply's last 2 d + kLoopFree tokens (all after `start`) go round one stretch of d: twice, and kLoopFree tokens on
// (a line said twice and the next starting the same way is no cycle yet)
inline bool loop_cycle(const std::vector<int32_t>& text, int start, int d) {
    const int n = (int)text.size();
    if (n - 2 * d - kLoopFree < start) return false;
    for (int j = 1; j <= d + kLoopFree; ++j)
        if (text[n - j] != text[n - j - d]) return false;
    return true;
}
inline void loop_penalties(const int32_t* ids, int k, const std::vector<int32_t>& text, float* pen) {
    const int n = (int)text.size();
    std::fill(pen, pen + k, 0.0f);
    int start = n;  // the reply's own reasoning: after the last seal of an earlier reply's
    while (start > 0 && text[start - 1] != -1) --start;
    for (int i = n - 1; i >= kLoopFree; --i) {
        int m = 0;
        while (m < kLoopMax && i - 1 - m >= 0 && text[i - 1 - m] == text[n - 1 - m]) ++m;
        if (m < kLoopFree || (i > start && (n - i < kLoopFree || !loop_cycle(text, start, n - i)))) continue;
        const float p = 0.8f * std::pow(1.75f, (float)(m - kLoopFree));
        for (int j = 0; j < k; ++j)
            if (ids[j] == text[i]) pen[j] = std::max(pen[j], p);
    }
}

/// The text the loop guard looks back over: the reasoning (between `begin` and `end`) in the history before the reply
/// at `from`, each span sealed by a -1 no token matches, then the reply; up to kLoopWindow tokens of each part. Tool
/// output and the user's words are not in it: reasoning may quote them.
inline std::vector<int32_t> loop_text(const std::vector<int32_t>& h, size_t from, int32_t begin, int32_t end) {
    std::vector<int32_t> t;
    bool in = false;
    for (size_t k = from - std::min(from, kLoopWindow); k < from; ++k) {
        if (h[k] == begin) {
            in = true;
        } else if (in && h[k] == end) {
            in = false;
            t.push_back(-1);
        } else if (in) {
            t.push_back(h[k]);
        }
    }
    if (in) t.push_back(-1);
    t.insert(t.end(), h.begin() + (ptrdiff_t)std::max(from, h.size() - std::min(h.size(), kLoopWindow)), h.end());
    return t;
}

// A reasoning stuck in a loop that keeps rephrasing a few words ("Let me do it. OK. Calling.", which the penalties
// above cannot break: no long stretch repeats exactly): the reply's last kStuckWindow tokens hold fewer than
// kStuckDistinct distinct tokens, at least half of them end a kStuckGram-token phrase said earlier in the window, and
// at least kStuckSaid of them are in sentences or lines (ending at a `brk` token: brk[id] nonzero) said whole earlier
// in it; and so did the window kStuckHold tokens before. On real agent reasoning a healthy window holds 70 to 190
// distinct tokens of 256; the loops, mostly an agent narrating a tool call it never makes, under 40, saying the same
// short sentences again and again. Working with numbers and writing code also use few distinct tokens and repeat short
// phrases, but their lines change (a table's counter, a carry's limb): those closed sound reasoning.
constexpr int kStuckWindow = 256, kStuckDistinct = 40, kStuckHold = 64, kStuckGram = 4, kStuckSaid = 64;
inline bool loop_stuck(const std::vector<int32_t>& text, const std::vector<uint8_t>& brk) {
    const int n = (int)text.size();
    int start = n;  // the reply's own reasoning: after the last seal of an earlier reply's
    while (start > 0 && text[start - 1] != -1) --start;
    if (n - start < kStuckWindow + kStuckHold) return false;
    const auto hash = [&](int b, int e) {
        uint64_t h = 1469598103934665603ull;
        for (int k = b; k < e; ++k) h = (h ^ (uint32_t)text[k]) * 1099511628211ull;
        return h ^ (uint64_t)(e - b) << 56;
    };
    const auto stuck = [&](int end) {
        const int b = end - kStuckWindow;
        std::vector<int32_t> w(text.begin() + b, text.begin() + end);
        std::sort(w.begin(), w.end());
        if (std::unique(w.begin(), w.end()) - w.begin() >= kStuckDistinct) return false;
        std::vector<uint64_t> seen;
        int again = 0;
        for (int i = b + kStuckGram - 1; i < end; ++i) {
            const uint64_t h = hash(i - kStuckGram + 1, i + 1);
            again += std::find(seen.begin(), seen.end(), h) != seen.end();
            seen.push_back(h);
        }
        if (2 * again < kStuckWindow) return false;
        seen.clear();
        int said = 0;
        for (int i = b, s0 = b; i < end; ++i) {
            const int32_t t = text[i];
            if (t < 0 || (size_t)t >= brk.size() || brk[t] == 0) continue;
            const uint64_t h = hash(s0, i + 1);
            if (std::find(seen.begin(), seen.end(), h) != seen.end()) said += i + 1 - s0;
            seen.push_back(h);
            s0 = i + 1;
        }
        return said >= kStuckSaid;
    };
    return stuck(n) && stuck(n - kStuckHold);
}

/// Per vocabulary id, nonzero for a token that ends a line or a sentence (loop_stuck's `brk`): its text holds a
/// newline, or ends with '.', '!' or '?' and has no letter or digit. Byte-level BPE texts ('\xC4\x8A' is the newline).
inline std::vector<uint8_t> line_breaks(const std::vector<std::string>& tokens) {
    std::vector<uint8_t> brk(tokens.size(), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string& s = tokens[i];
        bool alnum = false;
        for (const char ch : s) alnum = alnum || std::isalnum((unsigned char)ch);
        const char last = s.empty() ? 0 : s.back();
        brk[i] = s.find("\xC4\x8A") != std::string::npos || (!alnum && (last == '.' || last == '!' || last == '?'));
    }
    return brk;
}

// Filler spirals ("Hmm — hmm, hmm. Hmm — hmm."): a filler word between thoughts that grows as the reasoning kept in
// the conversation primes more of it (on real agent sessions about 0.5% of reasoning words at a conversation's start,
// 15 to 30% late in the ones that spiral). Under the guard, once the reply's own reasoning holds kFillerMax filler
// tokens in its last kFillerWindow, they are no candidates. Sound reasoning holds at most 3 in any 64 tokens (the hard
// benchmark's replies without the cap); a cap at 2 fired inside it and cost answers (27 of 52 solved against 32
// without it), while the spirals reach 4 to 30.
constexpr int kFillerWindow = 64, kFillerMax = 4;
inline bool filler_full(const std::vector<int32_t>& text, const int32_t* filler, int nf) {
    const int n = (int)text.size();
    int start = n;
    while (start > 0 && text[start - 1] != -1) --start;
    int c = 0;
    for (int i = std::max(start, n - kFillerWindow); i < n; ++i)
        c += std::find(filler, filler + nf, text[i]) != filler + nf;
    return c >= kFillerMax;
}

/// A row's distribution from its n largest logits v (ids id, largest first): greedy (temperature 0) its best token,
/// else softmax at the temperature over the top_k, without those under min_p x the top token's probability, cut at
/// top_p; with `guard` (the reasoning so far), under the loop
/// guard, the `drop` tokens (nd of them) no candidates unless nothing else is; `close` (the token that ends the
/// reasoning, when it is stuck in a loop: loop_stuck) alone, if not -1.
inline Dist top_dist(const float* v0, const int32_t* id0, int n, float temperature, int top_k, float top_p, float min_p,
                     const std::vector<int32_t>* guard, int32_t close, const int32_t* drop = nullptr, int nd = 0) {
    if (close >= 0) {
        Dist d;
        d.ids = {close};
        d.p = {1.0};
        return d;
    }
    std::vector<float> v(v0, v0 + n);
    std::vector<int32_t> id(id0, id0 + n);
    if (guard != nullptr) {
        std::vector<float> pen(n);
        loop_penalties(id.data(), n, *guard, pen.data());
        const auto dropped = [&](int j) { return std::find(drop, drop + nd, id[j]) != drop + nd; };
        int kept = 0;
        for (int j = 0; j < n; ++j) kept += !dropped(j);
        std::vector<int> o(n);
        for (int j = 0; j < n; ++j) o[j] = j, v[j] = kept > 0 && dropped(j) ? -INFINITY : v[j] - pen[j];
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return v[a] > v[b]; });
        std::vector<float> v2(n);
        std::vector<int32_t> id2(n);
        for (int j = 0; j < n; ++j) v2[j] = v[o[j]], id2[j] = id[o[j]];
        v.swap(v2), id.swap(id2);
    }
    Dist d;
    if (temperature <= 0.0f) {
        d.ids = {id[0]};
        d.p = {1.0};
        return d;
    }
    int k = std::min(std::max(top_k, 1), n);
    while (k > 1 && std::isinf(v[k - 1])) --k;  // dropped candidates sort last
    double z = 0.0;
    std::vector<double> e(k);
    for (int j = 0; j < k; ++j) z += e[j] = std::exp((double)(v[j] - v[0]) / temperature);
    double c = 0.0;
    for (int j = 0; j < k; ++j) {
        if (j > 0 && e[j] < double(min_p) * e[0]) break;  // min-p: below a floor of the top token's probability
        d.ids.push_back(id[j]);
        d.p.push_back(e[j] / z);
        c += e[j] / z;
        if (c >= top_p) break;
    }
    for (auto& p : d.p) p /= c;
    return d;
}

/// The token at a fixed draft d: -1 when d is kept, else the token drawn in its place.
inline int32_t verify_fixed(const Dist& p, int32_t d, Rng& r) {
    return r.uniform() < p.of(d) ? -1 : draw(p, r, d);
}

/// A verified round, t[0] the pending token and t[1 .. T) drafts: kept(i) is -1 when draft t[i + 1] is kept, else the
/// token drawn in its place, which ends the round; after every draft kept, last() draws one more. A kept stop token
/// ends the round as the new pending token, nothing after it read (q4.h). out gets the kept drafts, then the new
/// pending token; returns how many tokens the round reads (the pending one and the kept drafts), out's count.
template <class Kept, class Last>
int settle_round(const int32_t* t, int T, const int32_t* stop, int n_stop, Kept kept, Last last, int32_t* out) {
    int n = 1;
    for (int i = 0; i + 1 < T; ++i) {
        const int32_t o = kept(i);
        const bool ends = o >= 0 || std::find(stop, stop + n_stop, t[i + 1]) != stop + n_stop;
        out[n - 1] = o >= 0 ? o : t[i + 1];
        if (ends) return n;
        ++n;
    }
    out[n - 1] = last();
    return n;
}

/// The token at draft d drawn from q (its nq candidates qt with probabilities qp, q(d) = qd): -1 when d is kept, else
/// the token drawn in its place.
inline int32_t verify_drawn(const Dist& p, const int32_t* qt, const float* qp, int nq, int32_t d, float qd, Rng& r) {
    if (r.uniform() * qd < p.of(d)) return -1;
    Dist res = p;
    double z = 0.0;
    for (size_t j = 0; j < res.ids.size(); ++j) {
        for (int c = 0; c < nq; ++c)
            if (qt[c] == res.ids[j]) res.p[j] = std::max(0.0, res.p[j] - (double)qp[c]);
        z += res.p[j];
    }
    return draw(z > 0.0 ? res : p, r);
}

}  // namespace q4
