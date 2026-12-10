// q4check: run the reference model on an id file and compare it, layer by layer, with oracle dumps (oracle/run.sh).
//   q4check MODEL.gguf IDS ORACLE_DIR
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ref.hpp"

static std::vector<float> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const size_t n = (size_t)f.tellg() / 4;
    f.seekg(0);
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    return v;
}

static double env_or(const char* k, double v) {
    const char* e = std::getenv(k);
    return e ? std::atof(e) : v;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: q4check MODEL.gguf IDS ORACLE_DIR [N]\n");
        return 2;
    }
    std::vector<int> toks;
    {
        std::ifstream in(argv[2]);
        std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (char& c : s)
            if (c == ',') c = ' ';
        std::istringstream ss(s);
        int v;
        while (ss >> v) toks.push_back(v);
    }
    const std::string od = argv[3];
    const int N = argc > 4 ? std::atoi(argv[4]) : (int)toks.size();
    q4::RefOptions o;
    o.gguf = argv[1];
    o.emulate_oracle = std::getenv("Q4_EMULATE") != nullptr;
    q4::RefModel m(o);
    const int V = m.n_vocab();
    std::map<std::string, std::vector<float>> oracle;
    auto ora = [&](const std::string& name) -> const std::vector<float>& {
        auto it = oracle.find(name);
        if (it == oracle.end()) it = oracle.emplace(name, load(od + "/" + name + ".f32")).first;
        return it->second;
    };
    const std::vector<float>& ologits = ora("logits");
    std::vector<std::string> fails;
    if (ologits.size() < (size_t)V * N) {
        std::fprintf(stderr, "FAIL: %s/logits.f32 holds %zu of the %d positions needed\n", od.c_str(),
                     ologits.size() / V, N);
        return 1;
    }
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    long nonfinite = 0, compared_layers = 0;
    // per (name), the worst relative L2 error over positions
    std::map<std::string, double> worst;
    std::map<std::string, double> at_last;
    int pos = 0;
    std::vector<float> host;
    auto dump = [&](const std::string& name, const float* dev, int64_t n) {
        std::string oname = name;
        int64_t per = n, skip = 0;
        if (name.rfind("hc_mixed", 0) == 0) {
            per = 2 * n;
        }  // the oracle has the attention mix then the ffn mix
        if (name.rfind("attn_out-", 0) == 0) oname = "attn_output-" + name.substr(9);  // the QSA o_proj output
        const std::vector<float>& r = ora(oname);
        if (r.size() < (size_t)per * (pos + 1)) return;
        host.resize(n);
        cudaMemcpy(host.data(), dev, n * 4, cudaMemcpyDeviceToHost);
        for (int64_t i = 0; i < n; ++i) nonfinite += !std::isfinite(host[i]);
        if (name.rfind("l_last-", 0) == 0) ++compared_layers;
        const float* ref = r.data() + (size_t)per * pos + skip;
        double num = 0, den = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double d = host[i] - ref[i];
            num += d * d;
            den += (double)ref[i] * ref[i];
        }
        const double rel = std::sqrt(num / (den + 1e-30));
        static const char* tr = std::getenv("Q4_TRACE");
        if (tr && name.find(tr) != std::string::npos)
            std::printf("  trace %-18s pos %2d rel %.3e\n", name.c_str(), pos, rel);
        double& w = worst[name];
        if (rel > w) w = rel;
        if (pos == N - 1) at_last[name] = rel;
    };
    std::vector<float> lg(V);
    FILE* ourlog = std::fopen((od + "/ours" + (o.emulate_oracle ? "_emul" : "") +
                               (std::getenv("Q4_PERTURB") ? "_perturbed" : "") + ".logits.f32")
                                  .c_str(),
                              "wb");
    double kl_sum = 0;
    std::vector<std::vector<int32_t>> ids(40);
    long route_total = 0, route_same = 0;
    std::vector<std::string> route_diff_layers;
    int agree = 0;
    double worst_logit = 0;
    for (pos = 0; pos < N; ++pos) {
        m.forward(toks[pos], pos, lg.data(), dump);
        if (perturb)
            for (int i = 0; i < V; ++i) lg[i] += 3.0f * std::sin(0.37f * (float)i + (float)pos);
        for (int i = 0; i < V; ++i) nonfinite += !std::isfinite(lg[i]);
        std::fwrite(lg.data(), 4, V, ourlog);
        const float* rl = ologits.data() + (size_t)V * pos;
        int a = 0, b = 0;
        double num = 0, den = 0;
        for (int i = 0; i < V; ++i) {
            if (lg[i] > lg[a]) a = i;
            if (rl[i] > rl[b]) b = i;
            const double d = lg[i] - rl[i];
            num += d * d;
            den += (double)rl[i] * rl[i];
        }
        const double rel = std::sqrt(num / den);
        worst_logit = std::max(worst_logit, rel);
        // KL(oracle || ours) over the full vocabulary
        double mo = rl[b], mu = lg[a], zo = 0, zu = 0;
        for (int i = 0; i < V; ++i) {
            zo += std::exp(rl[i] - mo);
            zu += std::exp(lg[i] - mu);
        }
        double kl = 0;
        for (int i = 0; i < V; ++i) {
            const double lpo = rl[i] - mo - std::log(zo), lpu = lg[i] - mu - std::log(zu);
            kl += std::exp(lpo) * (lpo - lpu);
        }
        kl_sum += kl;
        // routing: our top-8 per layer against the oracle's ffn_moe_topk-<layer> (i32, 8 per position)
        const auto& ours = m.last_routing();
        for (int il = 0; il < 40; ++il) {
            auto& r = ids[il];
            if (r.empty()) {
                std::ifstream fi(od + "/ffn_moe_topk-" + std::to_string(il) + ".i32", std::ios::binary);
                fi.seekg(0, std::ios::end);
                const size_t n = (size_t)fi.tellg() / 4;
                fi.seekg(0);
                r.resize(n);
                fi.read(reinterpret_cast<char*>(r.data()), n * 4);
            }
            if (r.size() < (size_t)8 * (pos + 1)) continue;
            int same = 0;
            for (int k = 0; k < 8; ++k)
                for (int k2 = 0; k2 < 8; ++k2) same += ours[il * 8 + k] == r[8 * pos + k2];
            route_total += 8;
            route_same += same;
            if (same < 8)
                route_diff_layers.push_back(std::to_string(pos) + ":" + std::to_string(il) + "(" +
                                            std::to_string(8 - same) + ")");
        }
        agree += a == b;
        std::printf("pos %2d tok %6d  argmax ours %6d oracle %6d %s  logits rel %.2e\n", pos, toks[pos], a, b,
                    a == b ? "  " : "!!", rel);
    }
    std::printf("\nargmax agreement %d / %d, worst logits rel %.2e, mean KL(oracle||ours) %.5f\n", agree, N,
                worst_logit, kl_sum / N);
    std::printf("routing: %ld of %ld expert picks the same; differing (pos:layer(n)):", route_same, route_total);
    for (auto& d : route_diff_layers) std::printf(" %s", d.c_str());
    std::printf("\n\n");
    std::printf("%-22s %12s %12s\n", "tensor", "worst rel", "last pos");
    for (const auto& [k, v] : worst) std::printf("%-22s %12.3e %12.3e\n", k.c_str(), v, at_last[k]);
    // 32 rows: a near-tie flips an argmax between full precision and llama.cpp's own rounding; KL is the measure
    const double min_argmax = env_or("Q4_MIN_ARGMAX", 0.9), max_kl = env_or("Q4_MAX_KL", 0.05),
                 min_route = env_or("Q4_MIN_ROUTE", 0.95);
    if (nonfinite) fails.push_back(std::to_string(nonfinite) + " non-finite values");
    if (compared_layers < 40L * N)
        fails.push_back("only " + std::to_string(compared_layers) + " of " + std::to_string(40L * N) +
                        " layer outputs compared (oracle files missing?)");
    if (agree < min_argmax * N) fails.push_back("argmax agreement " + std::to_string(agree) + "/" + std::to_string(N));
    if (kl_sum / N > max_kl) fails.push_back("mean KL " + std::to_string(kl_sum / N) + " > " + std::to_string(max_kl));
    if (route_total == 0 || route_same < min_route * route_total)
        fails.push_back("routing " + std::to_string(route_same) + "/" + std::to_string(route_total));
    std::fclose(ourlog);
    if (fails.empty()) {
        std::printf("PASS\n");
        return 0;
    }
    std::printf("FAIL:");
    for (auto& f : fails) std::printf(" [%s]", f.c_str());
    std::printf("\n");
    return 1;
}
