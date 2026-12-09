// q4moe: the MoE phase on one layer's real weights against a float64 host reference, and its speed as a CUDA graph.
//   q4moe MODEL.gguf [LAYER]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "moe.cuh"
#include "quant.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

struct Host {
    const uint8_t* p;
    uint64_t row_bytes;
};

static double dot_row(const Host& m, int64_t row, const std::vector<double>& x) {
    const uint8_t* r = m.p + row * m.row_bytes;
    double a = 0;
    for (size_t i = 0; i < x.size(); ++i) a += (double)q4::q4_elem(q4::T_IQ4_XS, r, (int64_t)i) * x[i];
    return a;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4moe MODEL.gguf [LAYER]\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    const std::string b = "blk." + std::string(argc > 2 ? argv[2] : "0") + ".";
    std::vector<void*> raws;
    auto up = [&](const std::string& n) {
        const q4::TensorInfo& t = f.need(b + n);
        uint8_t* d;
        CK(cudaMalloc(&d, t.bytes));
        CK(cudaMemcpy(d, f.data(t), t.bytes, cudaMemcpyHostToDevice));
        raws.push_back(d);
        return d;
    };
    q4::MoeRaw raw{};
    raw.gate = up("ffn_gate_exps.weight");
    raw.up = up("ffn_up_exps.weight");
    raw.down = up("ffn_down_exps.weight");
    raw.sh_gate = up("ffn_gate_shexp.weight");
    raw.sh_up = up("ffn_up_shexp.weight");
    raw.sh_down = up("ffn_down_shexp.weight");
    raw.router = reinterpret_cast<const float*>(up("ffn_gate_inp.weight"));
    raw.sh_router = reinterpret_cast<const float*>(up("ffn_gate_inp_shexp.weight"));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    q4::MoeWeights w = q4::moe_prepare(raw, st);
    for (void* p : raws) cudaFree(p);
    const float* hr = reinterpret_cast<const float*>(f.data(f.need(b + "ffn_gate_inp.weight")));
    const float* hsg = reinterpret_cast<const float*>(f.data(f.need(b + "ffn_gate_inp_shexp.weight")));
    const Host G{f.data(f.need(b + "ffn_gate_exps.weight")), 2048 / 256 * 136};
    const Host U{f.data(f.need(b + "ffn_up_exps.weight")), 2048 / 256 * 136};
    const Host D{f.data(f.need(b + "ffn_down_exps.weight")), 512 / 256 * 136};
    const Host SG{f.data(f.need(b + "ffn_gate_shexp.weight")), 2048 / 256 * 136};
    const Host SU{f.data(f.need(b + "ffn_up_shexp.weight")), 2048 / 256 * 136};
    const Host SD{f.data(f.need(b + "ffn_down_shexp.weight")), 512 / 256 * 136};

    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    const double max_rel = std::getenv("Q4_MAX_REL") ? std::atof(std::getenv("Q4_MAX_REL")) : 1e-4;
    int failures = 0;
    q4::MoeScratch s = q4::moe_alloc();
    constexpr size_t kFlushBytes = 256ull << 20;
    void* flush;
    CK(cudaMalloc(&flush, kFlushBytes));
    float *x, *y;
    CK(cudaMalloc(&x, 16 * 2048 * 4));
    CK(cudaMalloc(&y, 16 * 2048 * 4));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::printf("%3s %8s %8s %10s %10s %8s %8s\n", "T", "experts", "routing", "rel err", "us", "GB/s", "%862");
    for (int T : {1, 4, 8, 9, 16}) {
        std::vector<float> hx(16 * 2048);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        q4::moe_forward(w, x, T, s, y, st);
        CK(cudaStreamSynchronize(st));
        std::vector<float> hy(T * 2048);
        std::vector<int> kt(T * 8);
        int nu = 0;
        CK(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kt.data(), s.topk, kt.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&nu, s.count, 4, cudaMemcpyDeviceToHost));
        if (perturb) hy[hy.size() / 2] = -hy[hy.size() / 2] + 1.0f;
        double num = 0, den = 0;
        long bad = 0;
        int route_diff = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> xd(hx.begin() + t * 2048, hx.begin() + (t + 1) * 2048);
            std::vector<double> p(256);
            for (int e = 0; e < 256; ++e) {
                double a = 0;
                for (int i = 0; i < 2048; ++i) a += (double)hr[e * 2048 + i] * xd[i];
                p[e] = a;
            }
            const double m = *std::max_element(p.begin(), p.end());
            for (auto& v : p) v = std::exp(v - m);
            std::vector<int> id(256);
            std::iota(id.begin(), id.end(), 0);
            std::stable_sort(id.begin(), id.end(), [&](int a, int c) { return p[a] > p[c]; });
            double ws = 0;
            for (int k = 0; k < 8; ++k) ws += p[id[k]];
            for (int k = 0; k < 8; ++k)
                route_diff += std::find(kt.begin() + t * 8, kt.begin() + t * 8 + 8, id[k]) == kt.begin() + t * 8 + 8;
            std::vector<double> out(2048, 0.0), h(512);
            auto expert = [&](const Host& g, const Host& u, const Host& d, int64_t e, double wt) {
                for (int i = 0; i < 512; ++i) {
                    const double gv = dot_row(g, e * 512 + i, xd), uv = dot_row(u, e * 512 + i, xd);
                    h[i] = gv / (1 + std::exp(-gv)) * uv;
                }
                for (int o = 0; o < 2048; ++o) out[o] += wt * dot_row(d, e * 2048 + o, h);
            };
            for (int k = 0; k < 8; ++k) expert(G, U, D, id[k], p[id[k]] / ws);
            double sg = 0;
            for (int i = 0; i < 2048; ++i) sg += (double)hsg[i] * xd[i];
            expert(SG, SU, SD, 0, 1.0 / (1.0 + std::exp(-sg)));
            for (int o = 0; o < 2048; ++o) {
                const double d = hy[t * 2048 + o] - out[o];
                bad += !std::isfinite(hy[t * 2048 + o]);
                num += d * d;
                den += out[o] * out[o];
            }
        }
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        q4::moe_forward(w, x, T, s, y, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        // each timed run starts with the weights out of the 64 MiB L2, as in a real step
        constexpr int kIters = 50;
        std::vector<cudaEvent_t> ev(2 * kIters);
        for (auto& e : ev) cudaEventCreate(&e);
        for (int it = 0; it < kIters; ++it) {
            CK(cudaMemsetAsync(flush, it & 0xFF, kFlushBytes, st));
            cudaEventRecord(ev[2 * it], st);
            CK(cudaGraphLaunch(ge, st));
            cudaEventRecord(ev[2 * it + 1], st);
        }
        CK(cudaStreamSynchronize(st));
        float ms = 0;
        for (int it = 0; it < kIters; ++it) {
            float m1 = 0;
            cudaEventElapsedTime(&m1, ev[2 * it], ev[2 * it + 1]);
            ms += m1;
        }
        for (auto& e : ev) cudaEventDestroy(e);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        const double us = ms * 1000.0 / kIters, rel = std::sqrt(num / den);
        const double bytes = nu * 3.0 * 512 * 2048 * 136 / 256 + 257.0 * 2048 * 4;
        const bool ok = bad == 0 && route_diff == 0 && rel <= max_rel;
        failures += !ok;
        std::printf("%3d %8d %8d %10.2e %10.1f %8.1f %7.0f%%%s\n", T, nu, route_diff, rel, us, bytes / (us * 1e3),
                    100.0 * bytes / (us * 1e3) / 862.0, ok ? "" : "  FAIL");
    }
    q4::moe_free(s);
    q4::moe_release(w);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
