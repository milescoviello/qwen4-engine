// m5run - load a Mistral 5 checkpoint, read a prompt of token ids, decode greedily; prints ids and speeds.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "m5/engine.hpp"

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t a = tok.find_first_not_of(" \n\t[]");
        if (a == std::string::npos) continue;
        v.push_back(std::atoi(tok.c_str() + a));
    }
    return v;
}

int main(int argc, char** argv) {
    m5::Options o;
    std::string ids, ids_file, logits_file, force, hits_file;
    bool stepwise = false, check = false;
    int repeat = 1;
    int n = 16;
    int agree_from = -1;  // --mtp-agreement FROM: the MTP block's first drafts against the prompt's tokens
    int drafts = 0;       // --draft D: greedy decoding with D drafts a round, verified in one pass
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model")
            o.dir = next();
        else if (a == "--ids")
            ids = next();
        else if (a == "--ids-file")
            ids_file = next();
        else if (a == "-n")
            n = std::atoi(next().c_str());
        else if (a == "--ctx")
            o.ctx = std::atoi(next().c_str());
        else if (a == "--chunk")
            o.chunk = std::atoi(next().c_str());
        else if (a == "--keep-mib")
            o.vram_keep_mib = std::atoll(next().c_str());
        else if (a == "--logits")
            logits_file = next();
        else if (a == "--force")
            force = next();
        else if (a == "--bf16")
            o.bf16_all = true;
        else if (a == "--no-graphs")
            o.graphs = false;
        else if (a == "--one-graph")
            o.one_graph = true;
        else if (a == "--draft-vocab")
            o.draft_vocab = next();
        else if (a == "--draft-vocab-n")
            o.draft_vocab_n = std::atoi(next().c_str());
        else if (a == "--cpu-threads")
            o.cpu_threads = std::max(1, std::atoi(next().c_str()));
        else if (a == "--gpu-ram")
            o.gpu_ram = std::atoi(next().c_str());
        else if (a == "--profile")
            o.profile = true;
        else if (a == "--q8")
            o.q8 = std::atoi(next().c_str());
        else if (a == "--act8")
            o.act8 = true;
        else if (a == "--int8")
            o.act8 = o.int8 = true;
        else if (a == "--no-c12")
            o.c12 = false;
        else if (a == "--mtp-agreement")
            agree_from = std::atoi(next().c_str());
        else if (a == "--draft")
            drafts = std::atoi(next().c_str());
        else if (a == "--stepwise")
            stepwise = true;
        else if (a == "--mv-max")
            o.mv_max = std::atoi(next().c_str());
        else if (a == "--jitter")
            o.jitter = float(std::atof(next().c_str()));
        else if (a == "--repeat")
            repeat = std::atoi(next().c_str());
        else if (a == "--hits-db")
            o.hits = next();
        else if (a == "--mtp-file")
            o.mtp_file = next();
        else if (a == "--experts")
            o.experts = next();
        else if (a == "--hits")
            hits_file = next();
        else if (a == "--check-proj")
            check = true;
        else if (a == "--mix")
            o.mix = std::atoi(next().c_str());
        else {
            std::fprintf(stderr,
                         "usage: m5run --model DIR (--ids 1,2,3 | --ids-file F) [-n N] [--ctx N] [--chunk N] "
                         "[--keep-mib N] [--logits OUT.f32] [--force IDS] [--bf16] [--q8 MASK] [--no-c12] [--stepwise] "
                         "[--mv-max N] [--mix N] [--no-graphs | --one-graph [--gpu-ram PCT]] [--cpu-threads N] "
                         "[--draft-vocab F [--draft-vocab-n N]] "
                         "[--hits-db F] [--experts FILE]\n");
            return 2;
        }
    }
    if (!ids_file.empty()) {
        std::ifstream f(ids_file);
        std::stringstream s;
        s << f.rdbuf();
        ids = s.str();
    }
    std::vector<int32_t> prompt = parse_ids(ids);
    if (o.dir.empty() || prompt.empty()) {
        std::fprintf(stderr, "m5run: --model and a prompt are required\n");
        return 2;
    }
    try {
        double t0 = now();
        m5::Engine e(o);
        double t1 = now();
        std::fprintf(stderr, "loaded in %.1f s, %d resident VRAM expert slots, %d pinned RAM slots\n", t1 - t0,
                     e.expert_slots(), e.ram_slots());
        if (agree_from >= 0) {
            double r = e.mtp_agreement(prompt.data(), int(prompt.size()), agree_from);
            std::printf("MTP first drafts equal to the next token: %.1f%% of %d positions\n", 100 * r,
                        int(prompt.size()) - 2 - agree_from);
            return 0;
        }
        if (check) {
            auto w = e.check_proj(37);
            std::printf("matvec vs matmul: worst rel diff %.3e in %s\n", w.first, w.second.c_str());
            return 0;
        }
        std::vector<float> logits(logits_file.empty() ? 0 : m5::geo::V);
        for (int rep = 0; rep < repeat; ++rep) {
            if (rep) e.reset(), t1 = now();
            e.set_drafting(drafts > 0);
            float* lp = logits_file.empty() ? nullptr : logits.data();
            int tok = 0;
            if (stepwise)
                for (size_t i = 0; i < prompt.size(); ++i)
                    tok = e.feed(&prompt[i], 1, i + 1 == prompt.size() ? lp : nullptr);
            else
                tok = e.feed(prompt.data(), int(prompt.size()), lp);
            double t2 = now();
            if (!logits_file.empty()) {
                std::ofstream f(logits_file, std::ios::binary);
                f.write(reinterpret_cast<const char*>(logits.data()), logits.size() * 4);
            }
            auto s0 = e.stats();
            const m5::StoreStats p0 = e.store_stats();
            std::printf("%d", tok);
            std::fflush(stdout);
            std::vector<int32_t> forced = parse_ids(force);
            if (!forced.empty()) n = int(forced.size()) + 1;
            std::ofstream lf;
            if (!forced.empty() && !logits_file.empty()) lf.open(logits_file + ".steps", std::ios::binary);
            uint64_t drafted = 0, kept = 0;
            double t_draft = 0, t_verify = 0;
            int made = n - 1;  // tokens decoded after the first
            std::vector<float> vl;
            auto top = [](const float* l) { return int(std::max_element(l, l + m5::geo::V) - l); };
            for (int i = 1; drafts > 0 && i < n;) {
                int32_t t[m5::Engine::VMAX] = {tok};
                const double a0 = now();
                for (int d = 0; d < drafts; ++d) t[d + 1] = e.draft(t[d], d);
                const int T = drafts + 1;
                vl.resize(size_t(T) * m5::geo::V);
                const double a1 = now();
                e.verify(t, T, vl.data());
                t_draft += a1 - a0, t_verify += now() - a1;
                int k = 1, next = -1;
                for (int d = 0; d + 1 < T && next < 0; ++d) {
                    const int a = top(vl.data() + size_t(d) * m5::geo::V);
                    if (a == t[d + 1])
                        ++k, std::printf(",%d", a);
                    else
                        next = a;
                }
                if (next < 0) next = top(vl.data() + size_t(T - 1) * m5::geo::V);
                e.accept(k);
                std::printf(",%d", next);
                std::fflush(stdout);
                drafted += drafts, kept += k - 1, i += k, tok = next;
                made = i - 1;
            }
            for (int i = 1; drafts == 0 && i < n; ++i) {
                if (!forced.empty()) tok = forced[i - 1];
                tok = e.feed(&tok, 1, lf.is_open() ? logits.data() : nullptr);
                if (lf.is_open()) lf.write(reinterpret_cast<const char*>(logits.data()), logits.size() * 4);
                std::printf(",%d", tok);
                std::fflush(stdout);
            }
            double t3 = now();
            auto s1 = e.stats();
            std::printf("\n");
            if (!hits_file.empty()) {
                std::ofstream f(hits_file, std::ios::binary);
                f.write(reinterpret_cast<const char*>(e.expert_uses().data()), e.expert_uses().size() * 4);
            }
            std::fprintf(stderr, "prompt %zu tokens in %.2f s (%.1f tok/s); decode %d tokens in %.2f s (%.2f tok/s)\n",
                         prompt.size(), t2 - t1, prompt.size() / (t2 - t1), made, t3 - t2, made / (t3 - t2));
            std::fprintf(stderr, "prompt: %.2f s waiting for streamed experts\n", s0.t_bank);
            if (drafts > 0)
                std::fprintf(stderr,
                             "drafts: %llu of %llu kept (%.2f tokens a round); drafting %.2f s, verifying %.2f s\n",
                             (unsigned long long)kept, (unsigned long long)drafted,
                             1.0 + double(kept) * drafts / std::max<uint64_t>(drafted, 1), t_draft, t_verify);
            if (o.profile)
                std::fprintf(stderr,
                             "decode graphs (GPU): %.2f s before routing, %.2f s after, %.2f s between, %.2f s waiting "
                             "for the CPU experts\n",
                             s1.g_pre - s0.g_pre, s1.g_post - s0.g_post, s1.g_gap - s0.g_gap, s1.g_wait - s0.g_wait);
            std::fprintf(
                stderr,
                "decode: CPU experts %.2f s, RAM reads %.2f s; %llu of %llu experts on the CPU (%.0f%% of their "
                "hidden columns read)\n",
                s1.t_cpu - s0.t_cpu, s1.t_ram - s0.t_ram, (unsigned long long)(s1.cpu_experts - s0.cpu_experts),
                (unsigned long long)(s1.expert_uses - s0.expert_uses),
                s1.cpu_cols > s0.cpu_cols
                    ? 100.0 * double(s1.cpu_cols_read - s0.cpu_cols_read) / double(s1.cpu_cols - s0.cpu_cols)
                    : 0.0);
            if (o.profile)
                std::fprintf(stderr, "prompt blocks: GDP %.2f s, attention %.2f s, MoE %.2f s, dense %.2f s\n",
                             s0.t_gdp, s0.t_attn, s0.t_moe, s0.t_dense);
            std::fprintf(stderr, "decode: %.2f s waiting for routing, %.2f s for RAM reads, %.2f s CPU experts\n",
                         s1.t_route - s0.t_route, s1.t_ram - s0.t_ram, s1.t_cpu - s0.t_cpu);
            m5::StoreStats ss = e.store_stats();
            ss.vram_hits -= p0.vram_hits, ss.ram_hits -= p0.ram_hits, ss.disk_reads -= p0.disk_reads;
            ss.uploads -= p0.uploads, ss.demotions -= p0.demotions;
            std::fprintf(
                stderr,
                "decode experts on the CPU: %llu of %llu; store: %llu VRAM hits, %llu RAM hits, %llu disk reads, "
                "%llu uploads, %llu demoted\n",
                (unsigned long long)(s1.cpu_experts - s0.cpu_experts),
                (unsigned long long)(s1.expert_uses - s0.expert_uses), (unsigned long long)ss.vram_hits,
                (unsigned long long)ss.ram_hits, (unsigned long long)ss.disk_reads, (unsigned long long)ss.uploads,
                (unsigned long long)ss.demotions);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "m5run: %s\n", ex.what());
        return 1;
    }
    return 0;
}
