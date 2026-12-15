// q4moe: the MoE phase on one layer's real weights against a float64 host reference, and its speed as a CUDA graph.
//   q4moe MODEL.gguf [LAYER]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench.cuh"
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
    int type;
};

static double dot_row(const Host& m, int64_t row, const std::vector<double>& x) {
    const uint8_t* r = m.p + row * m.row_bytes;
    double a = 0;
    for (size_t i = 0; i < x.size(); ++i) a += (double)q4::q4_elem(m.type, r, (int64_t)i) * x[i];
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
    const int wtype = (int)f.need(b + "ffn_gate_exps.weight").type;
    raw.nl = wtype == q4::T_IQ4_NL;
    const uint64_t sb = raw.nl ? 8 * 18 : 136;  // bytes of 256 values
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    q4::MoeWeights w = q4::moe_prepare(raw, st);
    for (void* p : raws) cudaFree(p);
    const float* hr = reinterpret_cast<const float*>(f.data(f.need(b + "ffn_gate_inp.weight")));
    const float* hsg = reinterpret_cast<const float*>(f.data(f.need(b + "ffn_gate_inp_shexp.weight")));
    const Host G{f.data(f.need(b + "ffn_gate_exps.weight")), 2048 / 256 * sb, wtype};
    const Host U{f.data(f.need(b + "ffn_up_exps.weight")), 2048 / 256 * sb, wtype};
    const Host D{f.data(f.need(b + "ffn_down_exps.weight")), 512 / 256 * sb, wtype};
    const Host SG{f.data(f.need(b + "ffn_gate_shexp.weight")), 2048 / 256 * sb, wtype};
    const Host SU{f.data(f.need(b + "ffn_up_shexp.weight")), 2048 / 256 * sb, wtype};
    const Host SD{f.data(f.need(b + "ffn_down_shexp.weight")), 512 / 256 * sb, wtype};

    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    const double max_rel = std::getenv("Q4_MAX_REL") ? std::atof(std::getenv("Q4_MAX_REL")) : 1e-4;
    int failures = 0;
    q4::MoeScratch s = q4::moe_alloc();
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
        const double us = q4bench::kernel_us([&](cudaStream_t s2) { q4::moe_forward(w, x, T, s, y, s2); });
        const double rel = std::sqrt(num / den);
        const double bytes = nu * 3.0 * 512 * 2048 * sb / 256 + 257.0 * 2048 * 4;
        const bool ok = bad == 0 && route_diff == 0 && rel <= max_rel;
        failures += !ok;
        std::printf("%3d %8d %8d %10.2e %10.1f %8.1f %7.0f%%%s\n", T, nu, route_diff, rel, us, bytes / (us * 1e3),
                    100.0 * bytes / (us * 1e3) / 862.0, ok ? "" : "  FAIL");
    }
    // a prompt chunk through the chunk path (fp16 experts) against its windows through moe_forward: equal up to
    // rounding
    q4::MoeChunk mc = q4::moe_chunk_alloc();
    std::printf("%5s %8s %12s %12s %10s %8s %8s\n", "chunk", "experts", "rel/worst", "windows us", "chunk us", "GB/s",
                "%862");
    for (int n : {37, q4::kMaxChunk}) {
        float *cx, *cy, *wy;
        CK(cudaMalloc(&cx, (size_t)n * 2048 * 4));
        CK(cudaMalloc(&cy, (size_t)n * 2048 * 4));
        CK(cudaMalloc(&wy, (size_t)n * 2048 * 4));
        std::vector<float> hx((size_t)n * 2048);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(cx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        auto windows = [&](cudaStream_t s2) {
            for (int w0 = 0; w0 < n; w0 += 16)
                q4::moe_forward(w, cx + (size_t)w0 * 2048, std::min(16, n - w0), s, wy + (size_t)w0 * 2048, s2);
        };
        auto chunk = [&](cudaStream_t s2) { q4::moe_forward_chunk(w, cx, n, mc, cy, s2); };
        windows(st);
        chunk(st);
        CK(cudaStreamSynchronize(st));
        std::vector<float> a((size_t)n * 2048), b((size_t)n * 2048);
        std::vector<int> kt((size_t)n * 8);
        CK(cudaMemcpy(a.data(), wy, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), cy, b.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kt.data(), mc.topk, kt.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0, worst = 0;
        for (size_t i = 0; i < a.size(); ++i) den += (double)a[i] * a[i];
        const double rms = std::sqrt(den / a.size());
        if (perturb) b[b.size() / 3] += 10.0f * (float)rms;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - b[i];
            num += d * d;
            worst = std::max(worst, std::isfinite(d) ? std::fabs(d) / rms : 1e30);
        }
        const double rel = std::sqrt(num / den);
        const bool ok = std::isfinite(rel) && rel <= 3e-3 && worst <= 3e-2;
        std::vector<char> used(256, 0);
        for (int e : kt) used[e] = 1;
        const int nu = std::accumulate(used.begin(), used.end(), 0) + 1;
        const double wus = q4bench::kernel_us(windows), cus = q4bench::kernel_us(chunk);
        const double bytes = nu * 3.0 * 512 * 2048 * sb / 256 + 257.0 * 2048 * 4 * ((n + 15) / 16);
        failures += !ok;
        std::printf("%5d %8d %5.1e/%5.1e %12.1f %10.1f %8.1f %7.0f%%%s\n", n, nu, rel, worst, wus, cus,
                    bytes / (cus * 1e3), 100.0 * bytes / (cus * 1e3) / 862.0, ok ? "" : "  FAIL");
        for (float* p : {cx, cy, wy}) cudaFree(p);
    }
    // the odd experts in pinned host memory (read over PCIe): the same kernels on the same bytes give the same bits
    raw.gate = up("ffn_gate_exps.weight");
    raw.up = up("ffn_up_exps.weight");
    raw.down = up("ffn_down_exps.weight");
    raw.sh_gate = up("ffn_gate_shexp.weight");
    raw.sh_up = up("ffn_up_shexp.weight");
    raw.sh_down = up("ffn_down_shexp.weight");
    raw.router = reinterpret_cast<const float*>(up("ffn_gate_inp.weight"));
    raw.sh_router = reinterpret_cast<const float*>(up("ffn_gate_inp_shexp.weight"));
    bool in_vram[256];
    for (int e = 0; e < 256; ++e) in_vram[e] = e % 2 == 0;
    q4::MoeWeights wh = q4::moe_prepare(raw, st, in_vram);
    for (size_t i = 8; i < raws.size(); ++i) cudaFree(raws[i]);
    std::printf("%5s %8s %8s %10s %10s %8s %8s\n", "half", "experts", "differ", "vram us", "half us", "GB/s", "%862");
    for (int n : {1, 9, 16, q4::kMaxChunk}) {
        float *hx_d, *ya, *yb;
        CK(cudaMalloc(&hx_d, (size_t)n * 2048 * 4));
        CK(cudaMalloc(&ya, (size_t)n * 2048 * 4));
        CK(cudaMalloc(&yb, (size_t)n * 2048 * 4));
        std::vector<float> hx((size_t)n * 2048);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(hx_d, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        auto run = [&](const q4::MoeWeights& m, float* out, cudaStream_t s2) {
            if (n <= 16)
                q4::moe_forward(m, hx_d, n, s, out, s2);
            else
                q4::moe_forward_chunk(m, hx_d, n, mc, out, s2);
        };
        run(w, ya, st);
        run(wh, yb, st);
        CK(cudaStreamSynchronize(st));
        std::vector<float> a((size_t)n * 2048), c((size_t)n * 2048);
        std::vector<int> kt((size_t)n * 8);
        CK(cudaMemcpy(a.data(), ya, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c.data(), yb, c.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kt.data(), n <= 16 ? s.topk : mc.topk, kt.size() * 4, cudaMemcpyDeviceToHost));
        if (perturb) c[c.size() / 2] += 1.0f;
        long differ = 0;
        for (size_t i = 0; i < a.size(); ++i) differ += std::memcmp(&a[i], &c[i], 4) != 0;
        std::vector<char> used(256, 0);
        for (int e : kt) used[e] = 1;
        const int nu = std::accumulate(used.begin(), used.end(), 0) + 1;
        const double vus = q4bench::kernel_us([&](cudaStream_t s2) { run(w, ya, s2); });
        const double hus = q4bench::kernel_us([&](cudaStream_t s2) { run(wh, yb, s2); });
        const double bytes = nu * 3.0 * 512 * 2048 * sb / 256;
        failures += differ != 0;
        std::printf("%5d %8d %8ld %10.1f %10.1f %8.1f %7.0f%%%s\n", n, nu, differ, vus, hus, bytes / (hus * 1e3),
                    100.0 * bytes / (hus * 1e3) / 862.0, differ ? "  FAIL" : "");
        for (float* p : {hx_d, ya, yb}) cudaFree(p);
    }
    // the experts in host memory multiplied on the CPU (moe_use_cpu, Q4_CPU_EXPERTS threads, 8 by default): the same
    // bits as all in VRAM
    {
        q4::MoeScratch sc = q4::moe_alloc();
        q4::moe_use_cpu(sc, std::getenv("Q4_CPU_EXPERTS") ? std::atoi(std::getenv("Q4_CPU_EXPERTS")) : 8);
        std::printf("%5s %8s %10s %10s %10s\n", "cpu", "differ", "vram us", "gpu-host us", "cpu-host us");
        for (int n : {1, 5, 9, 16}) {
            float *hx_d, *ya, *yb, *yc;
            CK(cudaMalloc(&hx_d, (size_t)n * 2048 * 4));
            for (float** p : {&ya, &yb, &yc}) CK(cudaMalloc(p, (size_t)n * 2048 * 4));
            std::vector<float> hx((size_t)n * 2048);
            for (auto& v : hx) v = nd(rng);
            CK(cudaMemcpy(hx_d, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            q4::moe_forward(w, hx_d, n, s, ya, st);
            q4::moe_forward(wh, hx_d, n, sc, yc, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> a((size_t)n * 2048), c((size_t)n * 2048);
            CK(cudaMemcpy(a.data(), ya, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c.data(), yc, c.size() * 4, cudaMemcpyDeviceToHost));
            if (perturb) c[c.size() / 2] += 1.0f;
            long differ = 0;
            for (size_t i = 0; i < a.size(); ++i) differ += std::memcmp(&a[i], &c[i], 4) != 0;
            const double vus = q4bench::kernel_us([&](cudaStream_t s2) { q4::moe_forward(w, hx_d, n, s, ya, s2); });
            const double hus = q4bench::kernel_us([&](cudaStream_t s2) { q4::moe_forward(wh, hx_d, n, s, yb, s2); });
            const double cus = q4bench::kernel_us([&](cudaStream_t s2) { q4::moe_forward(wh, hx_d, n, sc, yc, s2); });
            failures += differ != 0;
            std::printf("%5d %8ld %10.1f %10.1f %10.1f%s\n", n, differ, vus, hus, cus, differ ? "  FAIL" : "");
            for (float* p : {hx_d, ya, yb, yc}) cudaFree(p);
        }
        q4::moe_free(sc);
    }
    // 16 experts trade places between VRAM and host memory (moe_swap): the same bits again
    {
        int swapped = 0;
        for (int a = 0, b = 1; a < 256 && b < 256 && swapped < 16; a += 2, b += 2) {
            q4::moe_swap(wh, a, b, st);
            ++swapped;
        }
        q4::moe_commit(wh, st);
        CK(cudaStreamSynchronize(st));
        long differ = 0;
        for (int n : {9, q4::kMaxChunk}) {
            float *hx_d, *ya, *yb;
            CK(cudaMalloc(&hx_d, (size_t)n * 2048 * 4));
            CK(cudaMalloc(&ya, (size_t)n * 2048 * 4));
            CK(cudaMalloc(&yb, (size_t)n * 2048 * 4));
            std::vector<float> hx((size_t)n * 2048);
            for (auto& v : hx) v = nd(rng);
            CK(cudaMemcpy(hx_d, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            for (const q4::MoeWeights* m : {&w, &wh}) {
                float* out = m == &w ? ya : yb;
                if (n <= 16)
                    q4::moe_forward(*m, hx_d, n, s, out, st);
                else
                    q4::moe_forward_chunk(*m, hx_d, n, mc, out, st);
            }
            CK(cudaStreamSynchronize(st));
            std::vector<float> a((size_t)n * 2048), c((size_t)n * 2048);
            CK(cudaMemcpy(a.data(), ya, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c.data(), yb, c.size() * 4, cudaMemcpyDeviceToHost));
            if (perturb) c[c.size() / 2] += 1.0f;
            for (size_t i = 0; i < a.size(); ++i) differ += std::memcmp(&a[i], &c[i], 4) != 0;
            for (float* p : {hx_d, ya, yb}) cudaFree(p);
        }
        failures += differ != 0;
        std::printf("after %d swaps: %ld values differ%s\n", swapped, differ, differ ? "  FAIL" : "");
        // 8 experts in host memory lent VRAM copies (moe_loan), then taken back: the same bits each time
        uint8_t* slots;
        const uint64_t eb = q4::moe_expert_bytes(wh.nl);
        CK(cudaMalloc(&slots, 8 * eb));
        std::vector<int> lent;
        for (int e = 0; e < 256 && lent.size() < 8; ++e)
            if (!q4::moe_in_vram(wh, e)) {
                q4::moe_loan(wh, e, slots + lent.size() * eb, st);
                lent.push_back(e);
            }
        for (int pass = 0; pass < 2; ++pass) {
            q4::moe_commit(wh, st);
            long d2 = 0;
            float *hx_d, *ya, *yb;
            CK(cudaMalloc(&hx_d, 9 * 2048 * 4));
            CK(cudaMalloc(&ya, 9 * 2048 * 4));
            CK(cudaMalloc(&yb, 9 * 2048 * 4));
            std::vector<float> hx(9 * 2048);
            for (auto& v : hx) v = nd(rng);
            CK(cudaMemcpy(hx_d, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            q4::moe_forward(w, hx_d, 9, s, ya, st);
            q4::moe_forward(wh, hx_d, 9, s, yb, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> a(9 * 2048), c(9 * 2048);
            CK(cudaMemcpy(a.data(), ya, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c.data(), yb, c.size() * 4, cudaMemcpyDeviceToHost));
            if (perturb) c[c.size() / 2] += 1.0f;
            for (size_t i = 0; i < a.size(); ++i) d2 += std::memcmp(&a[i], &c[i], 4) != 0;
            for (float* p : {hx_d, ya, yb}) cudaFree(p);
            failures += d2 != 0;
            std::printf("%s %zu lent copies: %ld values differ%s\n", pass ? "after taking back" : "with", lent.size(),
                        d2, d2 ? "  FAIL" : "");
            for (int e : lent)
                if (pass == 0) q4::moe_unloan(wh, e);
        }
        cudaFree(slots);
    }
    q4::moe_release(wh);
    q4::moe_chunk_free(mc);
    q4::moe_free(s);
    q4::moe_release(w);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
