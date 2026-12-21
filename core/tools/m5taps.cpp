#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "m5/engine.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(
            stderr,
            "usage: m5taps CHECKPOINT_DIR CONVERSATIONS.txt OUT [SPAN]\n"
            "  each line of CONVERSATIONS.txt is one conversation's comma-separated token ids, read with\n"
            "  drafting on; writes per position OUT.ids (int32 token, the model's greedy pick after it; -1 -1\n"
            "  ends a conversation), OUT.h16 (the final hidden row, fp16), OUT.topv and OUT.topi (its 32 top\n"
            "  logits, f32 and int32); M5_Q8, M5_ACT8 and M5_INT8 set the precisions as the server reads them\n");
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
        std::ifstream in(argv[2]);
        std::FILE* fi = std::fopen((std::string(argv[3]) + ".ids").c_str(), "wb");
        std::FILE* fh = std::fopen((std::string(argv[3]) + ".h16").c_str(), "wb");
        std::FILE* ftv = std::fopen((std::string(argv[3]) + ".topv").c_str(), "wb");
        std::FILE* fti = std::fopen((std::string(argv[3]) + ".topi").c_str(), "wb");
        if (!in || !fi || !fh || !ftv || !fti) throw std::runtime_error("m5taps: cannot open the input or the outputs");
        std::vector<float> h(size_t(span) * m5::geo::E);
        std::vector<__half> h16(h.size());
        std::vector<int32_t> picks(span), top_i(size_t(span) * m5::TOP_N);
        std::vector<float> top_v(size_t(span) * m5::TOP_N);
        std::string line;
        size_t convs = 0, rows = 0;
        while (std::getline(in, line)) {
            std::vector<int32_t> toks;
            std::stringstream ss(line);
            for (std::string t; std::getline(ss, t, ',');)
                if (!t.empty()) toks.push_back(std::atoi(t.c_str()));
            if (toks.size() < 2) continue;
            e.reset();
            e.set_drafting(true);
            e.hold_span(true);
            for (size_t a = 0; a < toks.size(); a += span) {
                const int n = int(std::min<size_t>(span, toks.size() - a));
                e.feed(toks.data() + a, n);
                e.last_rows(n, h.data(), picks.data(), top_v.data(), top_i.data());
                std::fwrite(top_v.data(), 4, size_t(n) * m5::TOP_N, ftv);
                std::fwrite(top_i.data(), 4, size_t(n) * m5::TOP_N, fti);
                for (size_t i = 0; i < size_t(n) * m5::geo::E; ++i) h16[i] = __float2half(h[i]);
                for (int t = 0; t < n; ++t) {
                    const int32_t pair[2] = {toks[a + t], picks[t]};
                    std::fwrite(pair, 4, 2, fi);
                }
                std::fwrite(h16.data(), 2, size_t(n) * m5::geo::E, fh);
                rows += size_t(n);
            }
            const int32_t end[2] = {-1, -1};
            std::fwrite(end, 4, 2, fi);
            std::fprintf(stderr, "m5taps: conversation %zu, %zu tokens (%zu rows in all)\n", ++convs, toks.size(),
                         rows);
        }
        std::fclose(fi);
        std::fclose(fh);
        std::fclose(ftv);
        std::fclose(fti);
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5taps: %s\n", x.what());
        return 1;
    }
    return 0;
}
