#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "m5/engine.hpp"

namespace {

constexpr int kPrefixSnap = 1;

std::vector<int32_t> parse(const std::string& line) {
    std::vector<int32_t> toks;
    std::stringstream ss(line);
    for (std::string t; std::getline(ss, t, ',');)
        if (!t.empty()) toks.push_back(std::atoi(t.c_str()));
    return toks;
}

class Taps {
public:
    Taps() = default;
    Taps(const std::string& base, int span) { open(base, span); }
    Taps(const Taps&) = delete;
    Taps& operator=(const Taps&) = delete;
    ~Taps() {
        for (std::FILE* f : {fi_, fh_, ftv_, fti_})
            if (f) std::fclose(f);
    }

    void open(const std::string& base, int span) {
        fi_ = std::fopen((base + ".ids").c_str(), "wb");
        fh_ = std::fopen((base + ".h16").c_str(), "wb");
        ftv_ = std::fopen((base + ".topv").c_str(), "wb");
        fti_ = std::fopen((base + ".topi").c_str(), "wb");
        if (!fi_ || !fh_ || !ftv_ || !fti_) throw std::runtime_error("m5taps: cannot open " + base + ".*");
        span_ = span;
        h_.resize(size_t(span) * m5::geo::E);
        h16_.resize(h_.size());
        picks_.resize(span);
        top_i_.resize(size_t(span) * m5::TOP_N);
        top_v_.resize(size_t(span) * m5::TOP_N);
    }

    void feed(m5::Engine& e, const std::vector<int32_t>& toks) {
        for (size_t a = 0; a < toks.size(); a += span_) {
            const int n = int(std::min<size_t>(span_, toks.size() - a));
            e.feed(toks.data() + a, n);
            e.last_rows(n, h_.data(), picks_.data(), top_v_.data(), top_i_.data());
            std::fwrite(top_v_.data(), 4, size_t(n) * m5::TOP_N, ftv_);
            std::fwrite(top_i_.data(), 4, size_t(n) * m5::TOP_N, fti_);
            for (size_t i = 0; i < size_t(n) * m5::geo::E; ++i) h16_[i] = __float2half(h_[i]);
            for (int t = 0; t < n; ++t) {
                const int32_t pair[2] = {toks[a + t], picks_[t]};
                std::fwrite(pair, 4, 2, fi_);
            }
            std::fwrite(h16_.data(), 2, size_t(n) * m5::geo::E, fh_);
            rows_ += size_t(n);
        }
    }

    void end() {
        const int32_t mark[2] = {-1, -1};
        std::fwrite(mark, 4, 2, fi_);
    }

    size_t rows() const { return rows_; }

private:
    std::FILE *fi_ = nullptr, *fh_ = nullptr, *ftv_ = nullptr, *fti_ = nullptr;
    int span_ = 0;
    size_t rows_ = 0;
    std::vector<float> h_;
    std::vector<__half> h16_;
    std::vector<int32_t> picks_, top_i_;
    std::vector<float> top_v_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(
            stderr,
            "usage: m5taps CHECKPOINT_DIR CONVERSATIONS.txt OUT [SPAN] [PREFIX.txt]\n"
            "  each line of CONVERSATIONS.txt is one conversation's comma-separated token ids, read with\n"
            "  drafting on; writes per position OUT.ids (int32 token, the model's greedy pick after it; -1 -1\n"
            "  ends a conversation), OUT.h16 (the final hidden row, fp16), OUT.topv and OUT.topi (its 32 top\n"
            "  logits, f32 and int32); M5_Q8, M5_ACT8 and M5_INT8 set the precisions as the server reads them.\n"
            "  PREFIX.txt: token ids every conversation continues (a shared system prompt), read once into\n"
            "  OUT.prefix.* and restored before each line\n");
        return 2;
    }
    try {
        m5::Options o;
        o.dir = argv[1];
        const int span = argc > 4 ? std::atoi(argv[4]) : 2048;
        o.span = span;
        o.ctx = 1 << 20;
        if (const char* q = std::getenv("M5_Q8")) o.q8 = std::atoi(q);
        if (const char* q = std::getenv("M5_ACT8")) o.act8 = std::atoi(q) != 0;
        if (const char* q = std::getenv("M5_INT8")) o.int8 = std::atoi(q) != 0;
        m5::Engine e(o);
        Taps out(argv[3], span);
        Taps pre;
        std::vector<int32_t> prefix;
        if (argc > 5) {
            std::ifstream pf(argv[5]);
            std::string pl;
            if (!pf || !std::getline(pf, pl)) throw std::runtime_error("m5taps: cannot read the prefix");
            prefix = parse(pl);
            pre.open(std::string(argv[3]) + ".prefix", span);
            e.reset();
            e.set_drafting(true);
            e.hold_span(true);
            pre.feed(e, prefix);
            pre.end();
            e.save(kPrefixSnap);
            std::fprintf(stderr, "m5taps: prefix of %zu tokens read once\n", prefix.size());
        }
        std::ifstream in(argv[2]);
        if (!in) throw std::runtime_error("m5taps: cannot open the conversations");
        std::string line;
        size_t convs = 0;
        while (std::getline(in, line)) {
            const std::vector<int32_t> toks = parse(line);
            if (toks.size() < 2) continue;
            if (prefix.empty()) {
                e.reset();
                e.set_drafting(true);
                e.hold_span(true);
            } else {
                e.restore(kPrefixSnap);
            }
            out.feed(e, toks);
            out.end();
            std::fprintf(stderr, "m5taps: conversation %zu, %zu tokens (%zu rows in all)\n", ++convs, toks.size(),
                         out.rows());
        }
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5taps: %s\n", x.what());
        return 1;
    }
    return 0;
}
