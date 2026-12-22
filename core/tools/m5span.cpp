#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "m5/engine.hpp"

static std::vector<float> read_span(const char* dir, int span_cpu, bool perturb, uint64_t* cpu_pairs) {
    m5::Options o;
    o.dir = dir;
    o.ctx = 4096;
    o.ram_max_mib = 8192;
    o.q8 = 5;
    o.act8 = o.int8 = true;
    o.span_cpu = span_cpu;
    m5::Engine e(o);
    std::vector<int32_t> p(1000);
    for (size_t i = 0; i < p.size(); ++i) p[i] = int32_t(1000 + (i * 37) % 900);
    if (perturb) p.back() = 2000;
    std::vector<float> logits(m5::geo::V);
    e.feed(p.data(), int(p.size()), logits.data());
    *cpu_pairs = e.stats().span_cpu_pairs;
    return logits;
}

static double kl(const std::vector<float>& a, const std::vector<float>& b) {
    double ma = a[0], mb = b[0];
    for (size_t i = 0; i < a.size(); ++i) ma = std::max(ma, double(a[i])), mb = std::max(mb, double(b[i]));
    double za = 0, zb = 0;
    for (size_t i = 0; i < a.size(); ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double la = a[i] - ma - std::log(za), lb = b[i] - mb - std::log(zb);
        d += std::exp(la) * (la - lb);
    }
    return d;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: m5span CHECKPOINT_DIR  (Q4_PERTURB=1 changes the last prompt token of the CPU read: it "
                     "must fail)\n");
        return 2;
    }
    try {
        uint64_t none = 0, cpu = 0;
        const std::vector<float> gpu = read_span(argv[1], 0, false, &none);
        const std::vector<float> mixed = read_span(argv[1], 8, std::getenv("Q4_PERTURB") != nullptr, &cpu);
        if (none != 0) throw std::runtime_error("the span read without M5_SPAN_CPU put pairs on the CPU");
        if (cpu == 0) throw std::runtime_error("the span read with M5_SPAN_CPU put no pairs on the CPU");
        const double d = kl(gpu, mixed);
        std::printf("a span with %llu pairs on the CPU: last-token KL %.6f against the GPU alone\n",
                    (unsigned long long)cpu, d);
        if (!(d < 2e-3)) throw std::runtime_error("the span read with the CPU differs beyond rounding");
        std::printf("span experts on the CPU: ok\n");
    } catch (const std::exception& x) {
        std::fprintf(stderr, "m5span: %s\n", x.what());
        return 1;
    }
    return 0;
}
