// m5taps: the MTP block's training data from Mistral 5 Nano: for each conversation (a line of comma-separated token
// ids), read in spans with drafting on, every position's token, final hidden row (fp16) and the model's greedy pick
// after it, appended to OUT.ids (int32 pairs: token, pick) and OUT.h16 ([n][E] fp16). Conversations end with a pair
// (-1, -1).
// usage: m5taps CHECKPOINT_DIR CONVERSATIONS.txt OUT [SPAN]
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
        std::fprintf(stderr, "usage: m5taps CHECKPOINT_DIR CONVERSATIONS.txt OUT [SPAN]\n");
        return 2;
    }
    try {
        m5::Options o;
        o.dir = argv[1];
        const int span = argc > 4 ? std::atoi(argv[4]) : 2048;
        o.span = span;
        o.ctx = 1 << 20;
        m5::Engine e(o);
        std::ifstream in(argv[2]);
        std::FILE* fi = std::fopen((std::string(argv[3]) + ".ids").c_str(), "wb");
        std::FILE* fh = std::fopen((std::string(argv[3]) + ".h16").c_str(), "wb");
        if (!in || !fi || !fh) throw std::runtime_error("m5taps: cannot open the input or the outputs");
        std::vector<float> h(size_t(span) * m5::geo::E);
        std::vector<__half> h16(h.size());
        std::vector<int32_t> picks(span);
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
                e.last_rows(n, h.data(), picks.data());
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
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5taps: %s\n", x.what());
        return 1;
    }
    return 0;
}
