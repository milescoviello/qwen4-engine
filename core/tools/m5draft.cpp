// m5draft - Mistral 5 decoding with MTP drafts is the same as without: greedy decoding of a prompt, then again with two
// drafts a round verified in one pass, must give the same tokens; Q4_PERTURB keeps every draft unverified (it fails).
//   m5draft CHECKPOINT_DIR [N]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "m5/engine.hpp"

// a fixed prompt of ordinary text-like tokens (a counting pattern the model continues)
static std::vector<int32_t> prompt_ids() {
    std::vector<int32_t> ids;
    for (int i = 0; i < 160; ++i) ids.push_back(1000 + (i * 37) % 900);
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: m5draft CHECKPOINT_DIR [N]\n");
        return 2;
    }
    const int n = argc > 2 ? std::atoi(argv[2]) : 48;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    try {
        m5::Options o;
        o.dir = argv[1];
        o.ctx = 4096;
        m5::Engine e(o);
        const std::vector<int32_t> p = prompt_ids();
        std::vector<int32_t> plain{e.feed(p.data(), int(p.size()))};
        while (int(plain.size()) < n) plain.push_back(e.feed(&plain.back(), 1));
        e.reset();
        e.set_drafting(true);
        std::vector<int32_t> drafted{e.feed(p.data(), int(p.size()))};
        std::vector<float> vl;
        int rounds = 0;
        while (int(drafted.size()) < n) {
            int32_t t[3] = {drafted.back()};
            for (int d = 0; d < 2; ++d) t[d + 1] = e.draft(t[d], d);
            vl.resize(3 * size_t(m5::geo::V));
            e.verify(t, 3, vl.data());
            int k = 1;
            int32_t next = -1;
            for (int d = 0; d < 2 && next < 0; ++d) {
                const float* row = vl.data() + size_t(d) * m5::geo::V;
                const int32_t a = int32_t(std::max_element(row, row + m5::geo::V) - row);
                if (a == t[d + 1] || perturb)
                    drafted.push_back(t[d + 1]), ++k;
                else
                    next = a;
            }
            if (next < 0) {
                const float* row = vl.data() + 2 * size_t(m5::geo::V);
                next = int32_t(std::max_element(row, row + m5::geo::V) - row);
            }
            e.accept(k);
            drafted.push_back(next);
            ++rounds;
        }
        drafted.resize(n);
        const int same = int(std::mismatch(plain.begin(), plain.end(), drafted.begin()).first - plain.begin());
        std::printf("drafted decoding: %d of %d tokens as without drafts, %.2f tokens a round\n", same, n,
                    double(n - 1) / rounds);
        std::printf(same == n ? "all passed\n" : "1 FAILED\n");
        return same == n ? 0 : 1;
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5draft: %s\n", x.what());
        return 1;
    }
}
