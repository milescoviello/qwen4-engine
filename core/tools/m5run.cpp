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
    std::string ids, ids_file, logits_file, force;
    bool stepwise = false, check = false;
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
        else if (a == "--stepwise")
            stepwise = true;
        else if (a == "--mv-max")
            o.mv_max = std::atoi(next().c_str());
        else if (a == "--jitter")
            o.jitter = float(std::atof(next().c_str()));
        else if (a == "--check-proj")
            check = true;
        else if (a == "--mix")
            o.mix = std::atoi(next().c_str());
        else {
            std::fprintf(
                stderr,
                "usage: m5run --model DIR (--ids 1,2,3 | --ids-file F) [-n N] [--ctx N] [--chunk N] "
                "[--keep-mib N] [--logits OUT.f32] [--force IDS] [--bf16] [--stepwise] [--mv-max N] [--mix N]\n");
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
        std::fprintf(stderr, "loaded in %.1f s, %d expert slots\n", t1 - t0, e.expert_slots());
        if (check) {
            auto w = e.check_proj(37);
            std::printf("matvec vs matmul: worst rel diff %.3e in %s\n", w.first, w.second.c_str());
            return 0;
        }
        std::vector<float> logits(logits_file.empty() ? 0 : m5::geo::V);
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
        std::fprintf(stderr, "prompt %zu tokens in %.2f s (%.1f tok/s); decode %d tokens in %.2f s (%.2f tok/s)\n",
                     prompt.size(), t2 - t1, prompt.size() / (t2 - t1), n - 1, t3 - t2, (n - 1) / (t3 - t2));
        std::fprintf(stderr, "experts: prompt %llu uses %llu loads; decode %llu uses %llu loads\n",
                     (unsigned long long)s0.expert_uses, (unsigned long long)s0.expert_loads,
                     (unsigned long long)(s1.expert_uses - s0.expert_uses),
                     (unsigned long long)(s1.expert_loads - s0.expert_loads));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "m5run: %s\n", ex.what());
        return 1;
    }
    return 0;
}
