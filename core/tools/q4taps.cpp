// q4taps: training data for the drafter. For each prompt (a line of comma-separated token ids) the engine's greedy
// continuation of N tokens (drafted and verified, so the tokens of plain greedy decoding), and for every position the
// engine ran, its token and the drafter's inputs (the tap layers' mixed streams, the drafter's context) in bf16.
//   q4taps MODEL.gguf PACK VOCAB PROMPTS OUT_DIR N [TAIL]
// TAIL: keep only the last TAIL positions of each prompt (the drafter attends 2,048 back, so long agent prompts need
// no more); a sequence's positions then count from its first kept one. A start that prompts in a row share (an
// agent's system prompt and tools) is read once: the next ones go back to a checkpoint there and get their kept rows
// before it, and the drafter's context of its last 2,048 positions, from copies; the output equals reading each
// prompt alone.
// OUT_DIR/tokens.i32: the sequences' tokens back to back; OUT_DIR/taps.bf16: [position][taps][2048] in the same order;
// OUT_DIR/seqs.txt: a line per sequence: its first position in those files, its prompt length and its length;
// OUT_DIR/drafts.i32: per draft the engine made, 2 + K int32: the sequence, the anchor's position, the drafts.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "df2.hpp"
#include "df2pack.hpp"
#include "engine.hpp"
#include "gguf.hpp"

namespace {

constexpr int NE = 2048, K = q4::Drafter::kDrafts;

std::vector<std::vector<int32_t>> read_prompts(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("q4taps: cannot open " + path);
    std::vector<std::vector<int32_t>> out;
    for (std::string line; std::getline(f, line);) {
        std::vector<int32_t> ids;
        std::stringstream ss(line);
        for (std::string x; std::getline(ss, x, ',');)
            if (!x.empty()) ids.push_back(std::stoi(x));
        if (!ids.empty()) out.push_back(std::move(ids));
    }
    if (out.empty()) throw std::runtime_error("q4taps: no prompts in " + path);
    return out;
}

// n rows of the engine's taps (from row r0) as bf16 (round to nearest even), and the taps file they go to
class TapWriter {
public:
    TapWriter(const std::string& path, int ntap) : f_(std::fopen(path.c_str(), "wb")), row_((size_t)ntap * NE) {
        if (f_ == nullptr) throw std::runtime_error("q4taps: cannot write " + path);
    }
    ~TapWriter() { std::fclose(f_); }
    const std::vector<uint16_t>& convert(const float* taps_dev, int r0, int n) {
        buf_.resize(n * row_);
        half_.resize(n * row_);
        if (cudaMemcpy(buf_.data(), taps_dev + r0 * row_, n * row_ * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess)
            throw std::runtime_error("q4taps: tap copy failed");
        for (size_t i = 0; i < buf_.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &buf_[i], 4);
            half_[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return half_;
    }
    void put(const uint16_t* rows, size_t n) {
        if (std::fwrite(rows, 2, n * row_, f_) != n * row_) throw std::runtime_error("q4taps: tap write failed");
    }
    void write(const float* taps_dev, int r0, int n) { put(convert(taps_dev, r0, n).data(), n); }
    size_t row() const { return row_; }

private:
    std::FILE* f_;
    size_t row_;
    std::vector<float> buf_;
    std::vector<uint16_t> half_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 7 && argc != 8) {
        std::fprintf(stderr, "usage: q4taps MODEL.gguf PACK VOCAB PROMPTS OUT_DIR N [TAIL]\n");
        return 2;
    }
    const size_t tail = argc == 8 ? (size_t)std::atoll(argv[7]) : SIZE_MAX;
    const auto prompts = read_prompts(argv[4]);
    const std::string out_dir = argv[5];
    const int n = std::atoi(argv[6]);
    // drafts are verified up to the first the selector gives less than this probability (speed only)
    const float conf = std::getenv("Q4_DRAFT_CONF") ? (float)std::atof(std::getenv("Q4_DRAFT_CONF")) : 0.4f;
    size_t longest = 0;
    for (const auto& p : prompts) longest = std::max(longest, p.size());
    q4::Df2Pack probe(argv[2]);
    q4::EngineOptions o;
    o.gguf = argv[1];
    q4::expert_options_from_env(o);
    o.max_ctx = std::max(2048, ((int)longest + n + 32 + 63) / 64 * 64);
    for (int t : probe.cfg_ints("taps")) o.taps.push_back(t + 1);  // a tap is the next layer's attention input
    const int ntap = (int)o.taps.size();
    q4::Engine e(o);
    q4::GgufFile f(argv[1]);
    const q4::DeviceTable emb = e.token_embedding();
    q4::Drafter d(argv[2], q4::DrafterTarget{emb.data, emb.type, emb.row_bytes, &f, argv[3], o.expert_vram_mib > 0});
    TapWriter taps(out_dir + "/taps.bf16", ntap);
    std::FILE* tf = std::fopen((out_dir + "/tokens.i32").c_str(), "wb");
    std::FILE* sf = std::fopen((out_dir + "/seqs.txt").c_str(), "w");
    std::FILE* df = std::fopen((out_dir + "/drafts.i32").c_str(), "wb");
    if (tf == nullptr || sf == nullptr || df == nullptr) throw std::runtime_error("q4taps: cannot write to " + out_dir);
    // a checkpoint at the start a prompt shares with the next one (to a multiple of 16, so the chunks match reading
    // alone), reused by the prompts after it that share it; its kept rows on the host, the drafter's context rows on
    // the device
    std::vector<int32_t> start;  // the checkpoint's tokens
    size_t kept_from = 0, ctx_from = 0;
    std::vector<uint16_t> start_rows;  // taps of positions [kept_from, start.size())
    float* ctx_taps = nullptr;         // taps of positions [ctx_from, start.size())
    if (cudaMalloc(&ctx_taps, 2048 * taps.row() * sizeof(float)) != cudaSuccess)
        throw std::runtime_error("q4taps: no device memory for the shared start's taps");
    auto common = [](const std::vector<int32_t>& x, const std::vector<int32_t>& y) {
        size_t c = 0;
        while (c < std::min(x.size(), y.size()) && x[c] == y[c]) ++c;
        return c;
    };
    int64_t at = 0, generated = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& p = prompts[pi];
        std::vector<int32_t> seq;  // the positions kept, in order
        const size_t cut = p.size() > tail ? p.size() - tail : 0;
        size_t i = 0, make = 0;  // make: the checkpoint this prompt leaves, 0 for none
        if (!start.empty() && common(p, start) == start.size() && start.size() < p.size()) {
            e.restore(0, 0);
            for (size_t j = ctx_from; j < start.size(); j += 16)
                d.context(ctx_taps + (j - ctx_from) * taps.row(), 16, (int)j, e.stream());
            i = start.size();
            if (cut < i) {
                taps.put(start_rows.data() + (cut - kept_from) * taps.row(), i - cut);
                seq.insert(seq.end(), p.begin() + cut, p.begin() + i);
            }
        } else {
            e.reset();
            if (pi + 1 < prompts.size()) make = std::min(common(p, prompts[pi + 1]), p.size() - 1) / 16 * 16;
            start.assign(p.begin(), p.begin() + make);
            start_rows.clear();
            kept_from = make > tail ? make - tail : 0;
            ctx_from = make > 2048 ? make - 2048 : 0;
        }
        int32_t a[16];
        int last = 0;  // rows of the last chunk
        for (; i < p.size();) {
            const bool before = i < make;  // reading the start this prompt leaves as a checkpoint
            const size_t end = before ? std::min(make, i + 16) : std::min(p.size(), i + 16);
            const int T = last = (int)(end - i);
            e.forward_device(p.data() + i, T);
            d.context(e.taps(), T, (int)i, e.stream());
            if (before && i >= ctx_from &&
                cudaMemcpy(ctx_taps + (i - ctx_from) * taps.row(), e.taps(), T * taps.row() * sizeof(float),
                           cudaMemcpyDeviceToDevice) != cudaSuccess)
                throw std::runtime_error("q4taps: tap copy failed");
            const int r0 = (int)std::min<size_t>(T, cut > i ? cut - i : 0);
            const int s0 = (int)std::min<size_t>(T, kept_from > i ? kept_from - i : 0);
            if (r0 < T || (before && s0 < T)) {
                const auto& rows = taps.convert(e.taps(), 0, T);
                if (r0 < T) taps.put(rows.data() + r0 * taps.row(), T - r0);
                if (before && s0 < T) start_rows.insert(start_rows.end(), rows.begin() + s0 * taps.row(), rows.end());
            }
            e.argmax(a);
            seq.insert(seq.end(), p.begin() + i + r0, p.begin() + end);
            i = end;
            if (make > 0 && i == make) e.save(0, 0);
        }
        int32_t next = a[last - 1];
        int s = (int)p.size();
        while ((int)seq.size() < (int)(p.size() - cut) + n) {
            int32_t dr[K], w[K + 1];
            float pr[K];
            d.draft(next, s);
            d.read(dr, pr);
            const int32_t rec[2] = {(int32_t)pi, s - (int)cut};
            if (std::fwrite(rec, 4, 2, df) != 2 || std::fwrite(dr, 4, K, df) != (size_t)K)
                throw std::runtime_error("q4taps: write failed");
            int k = 0;
            while (k < K && pr[k] >= conf) ++k;
            w[0] = next;
            std::copy(dr, dr + k, w + 1);
            e.verify(w, k + 1);
            e.argmax(a);
            int m = 0;
            while (m < k && a[m] == dr[m]) ++m;
            d.context(e.taps(), m + 1, s, e.stream());
            taps.write(e.taps(), 0, m + 1);
            e.accept(m + 1);
            seq.insert(seq.end(), w, w + m + 1);
            next = a[m];
            s += m + 1;
        }
        if (std::fwrite(seq.data(), 4, seq.size(), tf) != seq.size()) throw std::runtime_error("q4taps: write failed");
        std::fprintf(sf, "%lld %zu %zu\n", (long long)at, p.size() - cut, seq.size());
        at += (int64_t)seq.size();
        generated += (int64_t)seq.size() - (int64_t)(p.size() - cut);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "prompt %zu / %zu: %zu positions, %lld generated in all, %.0f tok/s\n", pi + 1,
                     prompts.size(), seq.size(), (long long)generated, generated / sec);
    }
    cudaFree(ctx_taps);
    std::fclose(tf);
    std::fclose(sf);
    std::fclose(df);
    std::printf("%lld positions, %lld generated, in %s\n", (long long)at, (long long)generated, out_dir.c_str());
    return 0;
}
