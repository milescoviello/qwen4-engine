// q4hc: correctness and speed of the hyper-connection mix on real weights, against a double-precision reference.
//   q4hc MODEL.gguf [PREFIX...]   (a prefix names the norm, down and up tensors, e.g. blk.0.hc_attn_)
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "bench.cuh"
#include "gguf.hpp"
#include "hcmix.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

namespace {

constexpr int NE = 2048, HC = 4, HCD = NE * HC, LR = 256;

float bf16(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double sigm(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

void reference(const std::vector<float>& res, const float* norm, const uint16_t* down, int rows, const uint16_t* up,
               int T, std::vector<double>& lo_inj, std::vector<double>& mixed) {
    std::vector<double> xn(HCD);
    lo_inj.assign((size_t)T * rows, 0.0);
    mixed.assign((size_t)T * NE, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < HC; ++s) {
            double ss = 0.0;
            for (int i = 0; i < NE; ++i)
                ss += (double)res[(size_t)t * HCD + s * NE + i] * res[(size_t)t * HCD + s * NE + i];
            const double r = 1.0 / std::sqrt(ss / NE + 1e-6);
            for (int i = 0; i < NE; ++i)
                xn[s * NE + i] = res[(size_t)t * HCD + s * NE + i] * (double)norm[s * NE + i] * r;
        }
        for (int o = 0; o < rows; ++o) {
            double a = 0.0;
            for (int k = 0; k < HCD; ++k) a += bf16(down[(size_t)o * HCD + k]) * xn[k];
            lo_inj[(size_t)t * rows + o] = o < LR ? a / HC * sigm(a / HC) : a;
        }
        for (int i = 0; i < NE; ++i) {
            double m = 0.0;
            for (int s = 0; s < HC; ++s) {
                double a = 0.0;
                for (int k = 0; k < LR; ++k)
                    a += bf16(up[((size_t)s * NE + i) * LR + k]) * lo_inj[(size_t)t * rows + k];
                m += xn[s * NE + i] * sigm(a);
            }
            mixed[(size_t)t * NE + i] = m / HC;
        }
    }
}

// relative RMS error and the largest absolute error over the RMS of the reference
void compare(const std::vector<float>& h, const std::vector<double>& r, double& rel, double& maxr, long& bad) {
    double num = 0, den = 0, maxd = 0;
    for (size_t i = 0; i < h.size(); ++i) {
        bad += !std::isfinite(h[i]);
        maxd = std::max(maxd, std::fabs(h[i] - r[i]));
        num += (h[i] - r[i]) * (h[i] - r[i]);
        den += r[i] * r[i];
    }
    rel = std::sqrt(num / den);
    maxr = maxd / std::sqrt(den / (double)h.size());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4hc MODEL.gguf [PREFIX...]\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    std::vector<std::string> prefixes(argv + 2, argv + argc);
    if (prefixes.empty()) prefixes = {"blk.0.hc_attn_", "blk.0.hc_ffn_", "output_hc_"};
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    int failures = 0;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    q4::HcScratch s = q4::hc_alloc();
    q4::QAct qa, qr;
    q4::BAct ba, br;
    for (q4::QAct* q : {&qa, &qr}) {
        CK(cudaMalloc(&q->frag, q4::qact_frag_bytes(NE)));
        CK(cudaMalloc(&q->scale, q4::qact_scale_bytes(NE)));
    }
    for (q4::BAct* b : {&ba, &br}) CK(cudaMalloc(&b->frag, q4::bact_bytes(NE)));
    std::printf("%-16s %4s %3s %10s %10s %7s %9s %8s %6s\n", "mix", "rows", "T", "rel lo", "rel mixed", "bytes!=", "us",
                "GB/s", "%862");
    for (const auto& p : prefixes) {
        const q4::TensorInfo& tn = f.need(p + "norm.weight");
        const q4::TensorInfo& td = f.need(p == "output_hc_" ? p + "down.weight" : p + "down_inject.weight");
        const q4::TensorInfo& tu = f.need(p + "up.weight");
        if (tn.type != q4::TensorType::F32 || td.type != q4::TensorType::BF16 || tu.type != q4::TensorType::BF16)
            throw std::runtime_error(p + ": unexpected tensor types");
        const int rows = (int)td.shape[1];
        float *norm, *res, *lo, *mixed;
        uint16_t *down, *up;
        CK(cudaMalloc(&norm, tn.bytes));
        CK(cudaMalloc(&down, td.bytes));
        CK(cudaMalloc(&up, tu.bytes));
        CK(cudaMemcpy(norm, f.data(tn), tn.bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(down, f.data(td), td.bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(up, f.data(tu), tu.bytes, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&res, 16ull * HCD * 4));
        CK(cudaMalloc(&lo, 16ull * rows * 4));
        CK(cudaMalloc(&mixed, 16ull * NE * 4));
        std::vector<float> hres(16ull * HCD);
        for (auto& v : hres) v = nd(rng);
        CK(cudaMemcpy(res, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
        const float* hn = reinterpret_cast<const float*>(f.data(tn));
        const uint16_t* hd = reinterpret_cast<const uint16_t*>(f.data(td));
        const uint16_t* hu = reinterpret_cast<const uint16_t*>(f.data(tu));
        for (int T : {1, 4, 8, 9, 16}) {
            q4::hc_mix(res, norm, down, rows, up, T, s, lo, mixed, &qa, &ba, nullptr);
            q4::quantize_act(mixed, T, NE, qr, nullptr);
            q4::prep_bf16(mixed, T, NE, br, nullptr);
            CK(cudaDeviceSynchronize());
            // the fused int8 and BF16 inputs must equal what the standalone kernels make from mixed, byte for byte
            long diff = 0;
            for (auto [p, r, n] :
                 {std::tuple<const void*, const void*, uint64_t>{qa.frag, qr.frag, q4::qact_frag_bytes(NE)},
                  {qa.scale, qr.scale, q4::qact_scale_bytes(NE)},
                  {ba.frag, br.frag, q4::bact_bytes(NE)}}) {
                std::vector<uint8_t> hp(n), hr2(n);
                CK(cudaMemcpy(hp.data(), p, n, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hr2.data(), r, n, cudaMemcpyDeviceToHost));
                if (perturb) hp[n / 3] ^= 1;
                for (uint64_t i = 0; i < n; ++i) diff += hp[i] != hr2[i];
            }
            std::vector<float> hl((size_t)T * rows), hm((size_t)T * NE);
            CK(cudaMemcpy(hl.data(), lo, hl.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hm.data(), mixed, hm.size() * 4, cudaMemcpyDeviceToHost));
            if (perturb) hm[hm.size() / 2] = -hm[hm.size() / 2] + 1.0f;
            std::vector<double> rl, rm;
            reference(hres, hn, hd, rows, hu, T, rl, rm);
            double rel_l, max_l, rel_m, max_m;
            long bad = 0;
            compare(hl, rl, rel_l, max_l, bad);
            compare(hm, rm, rel_m, max_m, bad);
            const double us = q4bench::kernel_us(
                [&](cudaStream_t st) { q4::hc_mix(res, norm, down, rows, up, T, s, lo, mixed, &qa, &ba, st); });
            const double gbs = (double)(td.bytes + tu.bytes) / (us * 1e3);
            const bool ok = bad == 0 && diff == 0 && rel_l <= 1e-4 && rel_m <= 1e-4 && max_l <= 1e-3 && max_m <= 1e-3;
            failures += !ok;
            std::printf("%-16s %4d %3d %10.2e %10.2e %7ld %9.1f %8.1f %5.0f%%%s\n", p.c_str(), rows, T, rel_l, rel_m,
                        diff, us, gbs, 100.0 * gbs / 862.0, ok ? "" : "  FAIL");
        }
        cudaFree(norm);
        cudaFree(down);
        cudaFree(up);
        cudaFree(res);
        cudaFree(lo);
        cudaFree(mixed);
    }
    q4::hc_free(s);
    for (void* p : {(void*)qa.frag, (void*)qa.scale, (void*)qr.frag, (void*)qr.scale, (void*)ba.frag, (void*)br.frag})
        cudaFree(p);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
