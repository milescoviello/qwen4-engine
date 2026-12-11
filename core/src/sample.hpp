// Token choice for drafted rounds. A fixed draft d (greedy, or copied from context) is kept with p(d), and a rejection
// is drawn from p without d. A draft drawn from the drafter's distribution q is kept with min(1, p(d) / q(d)), and a
// rejection is drawn from max(0, p - q) (speculative sampling). Either way each token follows p exactly.
#pragma once
#include <algorithm>
#include <cstdint>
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

/// The token at a fixed draft d: -1 when d is kept, else the token drawn in its place.
inline int32_t verify_fixed(const Dist& p, int32_t d, Rng& r) {
    return r.uniform() < p.of(d) ? -1 : draw(p, r, d);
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
