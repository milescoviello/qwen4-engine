// m5run - load a Mistral 5 checkpoint, read a prompt of token ids, decode greedily; prints ids and speeds.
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
        else if (a == "--profile")
            o.profile = true;
        else if (a == "--q8")
            o.q8 = std::atoi(next().c_str());
        else if (a == "--no-c12")
            o.c12 = false;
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
                         "[--mv-max N] [--mix N]\n");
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
        if (check) {
            auto w = e.check_proj(37);
            std::printf("matvec vs matmul: worst rel diff %.3e in %s\n", w.first, w.second.c_str());
            return 0;
        }
        std::vector<float> logits(logits_file.empty() ? 0 : m5::geo::V);
        for (int rep = 0; rep < repeat; ++rep) {
            if (rep) e.reset(), t1 = now();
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
            for (int i = 1; i < n; ++i) {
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
                         prompt.size(), t2 - t1, prompt.size() / (t2 - t1), n - 1, t3 - t2, (n - 1) / (t3 - t2));
            std::fprintf(stderr, "prompt: %.2f s waiting for streamed experts\n", s0.t_bank);
            if (o.profile)
                std::fprintf(stderr, "decode graphs (GPU): %.2f s before routing, %.2f s after, %.2f s between\n",
                             s1.g_pre - s0.g_pre, s1.g_post - s0.g_post, s1.g_gap - s0.g_gap);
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
