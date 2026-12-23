#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "m5/engine.hpp"

static std::vector<int32_t> prompt_ids() {
    std::vector<int32_t> ids;
    for (int i = 0; i < 160; ++i) ids.push_back(1000 + (i * 37) % 900);
    return ids;
}

static void drafts_at_a_full_cache(const char* dir) {
    m5::Options o;
    o.dir = dir;
    o.ctx = 2 * o.kv_step;
    o.ram_max_mib = 8192;
    o.one_graph = true;
    m5::Engine e(o);
    e.set_drafting(true);
    std::vector<int32_t> p(size_t(o.kv_step));
    for (size_t i = 0; i < p.size(); ++i) p[i] = int32_t(1000 + (i * 37) % 900);
    int32_t next = e.feed(p.data(), int(p.size()));
    std::vector<float> vl(3 * size_t(m5::geo::V));
    for (int r = 0; r < 4; ++r) {
        int32_t t[3] = {next};
        for (int d = 0; d < 2; ++d) t[d + 1] = e.draft(t[d], d);
        e.verify(t, 3, vl.data());
        e.accept(1);
        const float* row = vl.data();
        next = int32_t(std::max_element(row, row + m5::geo::V) - row);
    }
    std::printf("drafts with the attention caches exactly full (%d positions): ok\n", o.kv_step);
}

static void draft_top_matches_the_draft(const char* dir, const char* vocab) {
    m5::Options o;
    o.dir = dir;
    o.ctx = 4096;
    o.ram_max_mib = 8192;
    o.one_graph = true;
    o.draft_sample = true;
    if (vocab) o.draft_vocab = vocab;
    m5::Engine e(o);
    e.set_drafting(true);
    const std::vector<int32_t> p = prompt_ids();
    int32_t next = e.feed(p.data(), int(p.size()));
    std::vector<float> vl(3 * size_t(m5::geo::V));
    for (int r = 0; r < 4; ++r) {
        int32_t t[3] = {next};
        for (int d = 0; d < 2; ++d) {
            t[d + 1] = e.draft(t[d], d);
            float v[m5::TOP_N];
            int32_t ids[m5::TOP_N];
            e.draft_top(v, ids);
            if (ids[0] != t[d + 1] || !std::is_sorted(v, v + m5::TOP_N, std::greater<float>()))
                throw std::runtime_error("the draft's top candidates do not start at its token, best first");
        }
        e.verify(t, 3, vl.data());
        e.accept(1);
        const float* row = vl.data();
        next = int32_t(std::max_element(row, row + m5::geo::V) - row);
    }
    std::printf("a draft's top %d candidates start at its token%s: ok\n", m5::TOP_N,
                vocab ? " (draft vocabulary)" : "");
}

static bool rough_head_finds_the_top(const m5::Options& head8, const char* ids_file, bool perturb) {
    constexpr int V = m5::geo::V, N = m5::TOP_N, ROUNDS = 200;
    m5::Options o = head8;
    o.ctx = 65536;
    o.rough_head = true;
    if (perturb) o.rough_margin = -4.f;
    m5::Engine e(o);
    e.set_drafting(true);
    std::vector<int32_t> p = prompt_ids();
    if (ids_file) {
        std::ifstream f(ids_file);
        p.clear();
        for (int32_t id; p.size() < 32768 && f >> id;) p.push_back(id), f.ignore(1, ',');
    }
    int32_t next = e.feed(p.data(), int(p.size()));
    std::vector<float> all(3 * size_t(V));
    int missed = 0, unlike = 0;
    for (int r = 0; r < ROUNDS; ++r) {
        int32_t t[3] = {next};
        for (int d = 0; d < 2; ++d) t[d + 1] = e.draft(t[d], d);
        float v[3 * N];
        int32_t ids[3 * N];
        e.verify_top(t, 3, v, ids);
        e.verified_logits(all.data());
        for (int k = 0; k < 3; ++k) {
            const float* row = all.data() + size_t(k) * V;
            std::vector<int32_t> best(V);
            std::iota(best.begin(), best.end(), 0);
            std::partial_sort(best.begin(), best.begin() + N, best.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            for (int i = 0; i < N; ++i) {
                missed += std::find(ids + k * N, ids + (k + 1) * N, best[i]) == ids + (k + 1) * N;
                unlike += v[k * N + i] != row[ids[k * N + i]];
            }
        }
        int k = 1;
        while (k < 3 && ids[(k - 1) * N] == t[k]) ++k;
        next = ids[(k - 1) * N];
        e.accept(k);
    }
    std::printf(
        "two-stage head, %d rows: %d of %d top tokens missed, %d logits unlike the full head's; at most %d "
        "candidates a row, %d full reads\n",
        3 * ROUNDS, missed, 3 * ROUNDS * N, unlike, e.stats().rough_rows, e.stats().rough_full);
    return missed == 0 && unlike == 0;
}

static bool drafted_as_plain(const m5::Options& o, int n, bool perturb, const char* what) {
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
    std::printf("drafted decoding%s: %d of %d tokens as without drafts, %.2f tokens a round\n", what, same, n,
                double(n - 1) / rounds);
    return same == n;
}

static std::vector<int32_t> undrafted(const char* dir, const char* experts, int n) {
    m5::Options o;
    o.dir = dir;
    o.ctx = 4096;
    o.mtp = false;
    o.ram_max_mib = 8192;
    if (experts) o.experts = experts;
    m5::Engine e(o);
    const std::vector<int32_t> p = prompt_ids();
    std::vector<int32_t> out{e.feed(p.data(), int(p.size()))};
    while (int(out.size()) < n) out.push_back(e.feed(&out.back(), 1));
    return out;
}

static void undrafted_from_the_expert_file(const char* dir, const char* experts) {
    const int n = 32;
    if (undrafted(dir, experts, n) != undrafted(dir, nullptr, n))
        throw std::runtime_error("without the MTP block, the expert file decodes otherwise than the checkpoint");
    std::printf("without the MTP block, the expert file decodes as the checkpoint (%d tokens): ok\n", n);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: m5draft CHECKPOINT_DIR [N [PROMPT.ids]]  (Q4_PERTURB=1 keeps every draft unverified: it "
                     "must fail)\n");
        return 2;
    }
    const int n = argc > 2 ? std::atoi(argv[2]) : 48;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    try {
        m5::Options o;
        o.dir = argv[1];
        o.ctx = 4096;
        o.ram_max_mib = 8192;
        m5::Options head8 = o;
        head8.q8 = 4;
        head8.one_graph = true;
        if (const char* v = std::getenv("M5_DRAFT_VOCAB")) head8.draft_vocab = v;
        if (!drafted_as_plain(o, n, perturb, "") ||
            !drafted_as_plain(head8, n, perturb, " (one graph, drafts on the 8-bit head)") ||
            !rough_head_finds_the_top(head8, argc > 3 ? argv[3] : nullptr, perturb)) {
            std::printf("1 FAILED\n");
            return 1;
        }
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5draft: %s\n", x.what());
        return 1;
    }
    try {
        drafts_at_a_full_cache(argv[1]);
        draft_top_matches_the_draft(argv[1], nullptr);
        if (const char* v = std::getenv("M5_DRAFT_VOCAB")) draft_top_matches_the_draft(argv[1], v);
        if (const char* x = std::getenv("M5_EXPERTS")) undrafted_from_the_expert_file(argv[1], x);
        std::printf("all passed\n");
        return 0;
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5draft: %s\n", x.what());
        return 1;
    }
}
