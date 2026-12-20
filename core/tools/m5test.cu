// m5test - the Mistral 5 kernels against a CPU reference on checkpoint weights: dense matvec (BF16, FP8), routed
// experts (MXFP4); the 12.5-bit BF16 format against BF16 itself, bit for bit; the expert store's copies against the
// checkpoint, byte for byte.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "m5/c12.cuh"
#include "m5/cpuexp.hpp"
#include "m5/gemm.cuh"
#include "m5/geo.hpp"
#include "m5/kern.cuh"
#include "m5/st.hpp"
#include "m5/store.hpp"
#include "m5/vision.hpp"
#include "m5check.cuh"

using namespace m5;
using namespace m5::geo;

using namespace m5check;

// the 12.5-bit format: back to the same BF16 bits, and the matvec and matmul give the BF16 kernels' sums bit for bit
static void test_c12(const Checkpoint& c, const std::string& name, int rows, int cols, bool sums) {
    const Tensor& w = c.get(name, DType::BF16, {rows, cols});
    const uint16_t* W = reinterpret_cast<const uint16_t*>(w.data);
    std::vector<uint16_t> wh(W, W + size_t(rows) * cols), in(wh);
    if (perturb) in[1] ^= 1;
    uint16_t *dw = dev(wh), *din = dev(in), *dback;
    uint8_t* dp;
    int* bad;
    cudaMalloc(&dp, c12_bytes(rows, cols));
    cudaMalloc(&dback, wh.size() * 2);
    cudaMalloc(&bad, 4);
    cudaMemset(bad, 0, 4);
    to_c12(din, dp, rows, cols, bad, nullptr);
    c12_to_bf16(dp, dback, rows, cols, nullptr);
    int h = 0;
    std::vector<uint16_t> back(wh.size());
    cudaMemcpy(&h, bad, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(back.data(), dback, back.size() * 2, cudaMemcpyDeviceToHost);
    if (h) throw std::runtime_error(name + ": a block with more than 16 exponents");
    report_exact(name + " c12 round trip", differ(wh, back));
    if (sums) {
        const int T = 5, TG = 70;
        std::vector<float> x(size_t(TG) * cols);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37 * i) + 0.1 * std::cos(1.3 * i);
        std::vector<uint16_t> xb(2 * x.size());
        for (size_t i = 0; i < x.size(); ++i) xb[i] = to_bf(x[i]), xb[x.size() + i] = to_bf(x[i] - bf(to_bf(x[i])));
        float *dx = dev(x), *dy;
        uint16_t* dxb = dev(xb);
        cudaMalloc(&dy, size_t(TG) * rows * 4);
        std::vector<float> yb(size_t(T) * rows), yc(yb.size()), gb(size_t(TG) * rows), gc(gb.size());
        Mat m;
        m.fmt = Fmt::BF16, m.rows = rows, m.cols = cols, m.w = dw;
        mv(m, dx, cols, dy, rows, T, nullptr);
        cudaMemcpy(yb.data(), dy, yb.size() * 4, cudaMemcpyDeviceToHost);
        gemm(GemmW{WFmt::BF16, rows, cols, dw, nullptr}, dxb, cols, TG, dy, rows, nullptr);
        cudaMemcpy(gb.data(), dy, gb.size() * 4, cudaMemcpyDeviceToHost);
        m.fmt = Fmt::C12, m.w = dp;
        mv(m, dx, cols, dy, rows, T, nullptr);
        cudaMemcpy(yc.data(), dy, yc.size() * 4, cudaMemcpyDeviceToHost);
        gemm(GemmW{WFmt::C12, rows, cols, dp, nullptr}, dxb, cols, TG, dy, rows, nullptr);
        cudaMemcpy(gc.data(), dy, gc.size() * 4, cudaMemcpyDeviceToHost);
        report_exact(name + " c12 matvec T=5", differ(yb, yc));
        report_exact(name + " c12 matmul T=70", differ(gb, gc));
        cudaFree(dx), cudaFree(dy), cudaFree(dxb);
    }
    cudaFree(dw), cudaFree(din), cudaFree(dback), cudaFree(dp), cudaFree(bad);
}

// each token's sums the same bits whether it is multiplied alone or among T (drafts verified in one pass decode as
// they would one at a time), in every weight format
static void test_mv_tokens(const Checkpoint& c, const std::string& name, int rows, int cols) {
    const int T = 5;
    const Tensor& w = c.get(name + ".weight", DType::BF16, {rows, cols});
    const Tensor& s = c.get(name + ".qscale_weight", DType::F32, {rows, cols / 32});
    std::vector<uint16_t> wh(reinterpret_cast<const uint16_t*>(w.data),
                             reinterpret_cast<const uint16_t*>(w.data) + size_t(rows) * cols);
    std::vector<float> sh(reinterpret_cast<const float*>(s.data),
                          reinterpret_cast<const float*>(s.data) + size_t(rows) * cols / 32);
    std::vector<float> x(size_t(T) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37 * i) + 0.1 * std::cos(1.3 * i);
    uint16_t* dw = dev(wh);
    float *ds = dev(sh), *dx = dev(x), *dy, *df;
    uint8_t *d8, *dc;
    int8_t *de, *dq;
    int* bad;
    cudaMalloc(&dy, size_t(T) * rows * 4);
    cudaMalloc(&d8, size_t(rows) * cols);
    cudaMalloc(&de, size_t(rows) * cols / 32);
    cudaMalloc(&dq, size_t(rows) * cols);
    cudaMalloc(&df, size_t(rows) * cols / 32 * 4);
    cudaMalloc(&dc, c12_bytes(rows, cols));
    cudaMalloc(&bad, 4);
    cudaMemset(bad, 0, 4);
    to_fp8(dw, ds, d8, de, rows, cols, nullptr);
    to_q8(dw, dq, df, rows, cols, nullptr);
    to_c12(dw, dc, rows, cols, bad, nullptr);
    int h = 0;
    cudaMemcpy(&h, bad, 4, cudaMemcpyDeviceToHost);
    Mat ms[4];
    ms[0].fmt = Fmt::BF16, ms[0].w = dw;
    ms[1].fmt = Fmt::FP8, ms[1].w = d8, ms[1].s = de;
    ms[2].fmt = Fmt::Q8, ms[2].w = dq, ms[2].f = df;
    ms[3].fmt = Fmt::C12, ms[3].w = dc;
    const char* names[4] = {"bf16", "fp8", "int8", "c12"};
    // a matrix with a block of more than 16 exponents has no 12.5-bit form (the engine keeps it BF16)
    if (h) std::printf("%-34s no 12.5-bit form (a block of more than 16 exponents)\n", (name + " c12").c_str());
    for (int f = 0; f < (h ? 3 : 4); ++f) {
        Mat& m = ms[f];
        m.rows = rows, m.cols = cols;
        std::vector<float> all(size_t(T) * rows), one(all.size());
        mv(m, dx, cols, dy, rows, T, nullptr);
        cudaMemcpy(all.data(), dy, all.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < T; ++t) {
            mv(m, dx + size_t(perturb && t == 2 ? 3 : t) * cols, cols, dy, rows, 1, nullptr);
            cudaMemcpy(one.data() + size_t(t) * rows, dy, size_t(rows) * 4, cudaMemcpyDeviceToHost);
        }
        report_exact(name + " " + names[f] + " T=5 vs alone", differ(all, one));
    }
    cudaFree(dw), cudaFree(ds), cudaFree(dx), cudaFree(dy), cudaFree(df), cudaFree(d8), cudaFree(dc), cudaFree(de);
    cudaFree(dq), cudaFree(bad);
}

static void test_mv(const Checkpoint& c, const std::string& name, int rows, int cols, int T) {
    const Tensor& w = c.get(name + ".weight", DType::BF16, {rows, cols});
    const Tensor& s = c.get(name + ".qscale_weight", DType::F32, {rows, cols / 32});
    const uint16_t* W = reinterpret_cast<const uint16_t*>(w.data);
    const float* S = reinterpret_cast<const float*>(s.data);
    std::vector<float> x(size_t(T) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37 * i) + 0.1 * std::cos(1.3 * i);
    std::vector<double> ref(size_t(T) * rows), ref8(size_t(T) * rows);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double a = 0, a8 = 0;
            for (int k = 0; k < cols; ++k) {
                float wv = bf(W[size_t(r) * cols + k]), sc = S[size_t(r) * (cols / 32) + k / 32];
                a += double(wv) * x[size_t(t) * cols + k];
                a8 += double(e4m3_round(wv / sc) * sc) * x[size_t(t) * cols + k];
            }
            ref[size_t(t) * rows + r] = a, ref8[size_t(t) * rows + r] = a8;
        }
    if (perturb) x[0] += 1.f;
    float* dx = dev(x);
    float* dy;
    cudaMalloc(&dy, size_t(T) * rows * 4);
    std::vector<float> y(size_t(T) * rows);
    std::vector<uint16_t> wh(W, W + size_t(rows) * cols);
    std::vector<float> sh(S, S + size_t(rows) * cols / 32);
    uint16_t* dw = dev(wh);
    float* ds = dev(sh);
    Mat m;
    m.fmt = Fmt::BF16, m.rows = rows, m.cols = cols, m.w = dw;
    mv(m, dx, cols, dy, rows, T, nullptr);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report((name + " bf16 T=" + std::to_string(T)).c_str(), rel(ref, y), 1e-5);
    uint8_t* d8;
    int8_t* de;
    cudaMalloc(&d8, size_t(rows) * cols);
    cudaMalloc(&de, size_t(rows) * cols / 32);
    to_fp8(dw, ds, d8, de, rows, cols, nullptr);
    m.fmt = Fmt::FP8, m.w = d8, m.s = de;
    mv(m, dx, cols, dy, rows, T, nullptr);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report((name + " fp8 vs fp8 ref").c_str(), rel(ref8, y), 1e-5);
    report((name + " fp8 vs bf16 ref").c_str(), rel(ref, y), 5e-2);
    cudaFree(dx), cudaFree(dy), cudaFree(dw), cudaFree(ds), cudaFree(d8), cudaFree(de);
}

// the tensor-core matmul over T tokens against the CPU (BF16 inputs, fp64 sums), BF16 and FP8 weights
static void test_gemm(const Checkpoint& c, const std::string& name, int rows, int cols, int T) {
    const Tensor& w = c.get(name + ".weight", DType::BF16, {rows, cols});
    const Tensor& s = c.get(name + ".qscale_weight", DType::F32, {rows, cols / 32});
    const uint16_t* W = reinterpret_cast<const uint16_t*>(w.data);
    const float* S = reinterpret_cast<const float*>(s.data);
    std::vector<uint16_t> xb(size_t(T) * cols);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = to_bf(float(std::sin(0.37 * i) + 0.1 * std::cos(1.3 * i)));
    if (perturb) xb[0] = to_bf(bf(xb[0]) + 1.f);
    std::vector<double> ref(size_t(T) * rows), ref8(size_t(T) * rows);
    std::vector<float> wf(cols), w8(cols), xf(size_t(T) * cols);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf(xb[i]);
    if (perturb) xf[0] -= 1.f;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < cols; ++k) {
            float sc = S[size_t(r) * (cols / 32) + k / 32];
            wf[k] = bf(W[size_t(r) * cols + k]), w8[k] = e4m3_round(wf[k] / sc) * sc;
        }
        for (int t = 0; t < T; ++t) {
            double a = 0, a8 = 0;
            for (int k = 0; k < cols; ++k)
                a += double(wf[k]) * xf[size_t(t) * cols + k], a8 += double(w8[k]) * xf[size_t(t) * cols + k];
            ref[size_t(t) * rows + r] = a, ref8[size_t(t) * rows + r] = a8;
        }
    }
    std::vector<uint16_t> wh(W, W + size_t(rows) * cols), xsplit(xb);
    xsplit.resize(2 * xb.size(), 0);  // the BF16 inputs are exact: a zero second plane
    std::vector<float> sh(S, S + size_t(rows) * cols / 32);
    uint16_t *dw = dev(wh), *dx = dev(xsplit);
    float* ds = dev(sh);
    float* dy;
    cudaMalloc(&dy, size_t(T) * rows * 4);
    std::vector<float> y(size_t(T) * rows);
    gemm(GemmW{WFmt::BF16, rows, cols, dw, nullptr}, dx, cols, T, dy, rows, nullptr);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report((name + " gemm bf16 T=" + std::to_string(T)).c_str(), rel(ref, y), 1e-5);
    // one activation plane (M5_ACT8): the inputs are BF16 already, so the same sums
    gemm(GemmW{WFmt::BF16, rows, cols, dw, nullptr, nullptr, 1}, dx, cols, T, dy, rows, nullptr);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report((name + " gemm bf16 one plane T=" + std::to_string(T)).c_str(), rel(ref, y), 1e-5);
    uint8_t* d8;
    int8_t* de;
    cudaMalloc(&d8, size_t(rows) * cols);
    cudaMalloc(&de, size_t(rows) * cols / 32);
    to_fp8(dw, ds, d8, de, rows, cols, nullptr);
    gemm(GemmW{WFmt::FP8, rows, cols, d8, de}, dx, cols, T, dy, rows, nullptr);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report((name + " gemm fp8 T=" + std::to_string(T)).c_str(), rel(ref8, y), 1e-5);
    cudaFree(dw), cudaFree(dx), cudaFree(ds), cudaFree(dy), cudaFree(d8), cudaFree(de);
}

// an expert as the store holds it (RAM and VRAM): its down projection grouped
static std::vector<uint8_t> ram_copy(std::vector<uint8_t> x) {
    group_down_host(x.data() + DOWN);
    return x;
}

// the grouped expert matmuls (up with sqrelu to BF16, then down to each pair's row) against the CPU
static void test_grouped(const Checkpoint& c, int layer) {
    static const float lut[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    const int experts[2] = {0, 3}, T = 150;
    std::vector<std::vector<uint8_t>> rec(2);
    for (int g = 0; g < 2; ++g) {
        std::string pre = "layers." + std::to_string(layer) + ".experts." + std::to_string(experts[g]);
        for (auto [suf, r, cc] : {std::tuple<const char*, int, int>{".w1.weight", FE, LAT / 2},
                                  {".w1.weight_scale", FE, LAT / 32},
                                  {".w2.weight", LAT, FE / 2},
                                  {".w2.weight_scale", LAT, FE / 32}}) {
            const Tensor& t = c.get(pre + suf, DType::U8, {r, cc});
            rec[g].insert(rec[g].end(), t.data, t.data + t.bytes);
        }
    }
    auto deq = [&](const uint8_t* codes, const uint8_t* sc, int cols, int r, int k) {
        uint8_t b = codes[size_t(r) * cols / 2 + k / 2];
        uint8_t ex = sc[size_t(r) * cols / 32 + k / 32];
        return lut[k & 1 ? b >> 4 : b & 15] * (ex ? std::ldexp(1.f, int(ex) - 127) : std::ldexp(1.f, -127));
    };
    std::vector<uint16_t> lat(size_t(T) * LAT);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = to_bf(float(std::sin(0.11 * i + 0.5)));
    // order positions: expert 0 takes tokens 0, 2, 4, ... (75), expert 3 takes tokens 1, 4, 7, ... (50)
    std::vector<int> token_of, pair_of;
    std::vector<int> start{0};
    for (int t = 0; t < T; t += 2) token_of.push_back(t), pair_of.push_back(t * K);
    start.push_back(int(token_of.size()));
    for (int t = 1; t < T; t += 3) token_of.push_back(t), pair_of.push_back(t * K + 1);
    start.push_back(int(token_of.size()));
    const int P = int(token_of.size());
    std::vector<double> yref(size_t(T) * K * LAT, 0.0);
    for (int g = 0; g < 2; ++g) {
        const uint8_t* e = rec[g].data();
        for (int i = start[g]; i < start[g + 1]; ++i) {
            std::vector<float> h(FE);
            for (int r = 0; r < FE; ++r) {
                double a = 0;
                for (int k = 0; k < LAT; ++k)
                    a += deq(e, e + W1B, LAT, r, k) * double(bf(lat[size_t(token_of[i]) * LAT + k]));
                double v = CLAMP * std::tanh(a / CLAMP);
                h[r] = float(v > 0 ? v * v : 0);
            }
            for (int r = 0; r < LAT; ++r) {
                double a = 0;
                for (int k = 0; k < FE; ++k) a += deq(e + W1B + S1B, e + W1B + S1B + W2B, FE, r, k) * double(h[k]);
                yref[size_t(pair_of[i]) * LAT + r] = a;
            }
        }
    }
    if (perturb) lat[0] = to_bf(bf(lat[0]) + 1.f);
    lat.resize(2 * lat.size(), 0);
    uint8_t *r0 = dev(ram_copy(rec[0])), *r1 = dev(ram_copy(rec[1]));
    std::vector<GemmTile> tiles;
    for (int g = 0; g < 2; ++g)
        for (int t0 = start[g]; t0 < start[g + 1]; t0 += 64)
            tiles.push_back({g ? r1 : r0, t0, std::min(t0 + 64, start[g + 1])});
    GemmTile* dt = dev(tiles);
    int *dtok = dev(token_of), *dpair = dev(pair_of);
    uint16_t* dl = dev(lat);
    uint16_t* dh;
    float* dy;
    cudaMalloc(&dh, size_t(P) * FE * 4);
    cudaMalloc(&dy, size_t(T) * K * LAT * 4);
    cudaMemset(dy, 0, size_t(T) * K * LAT * 4);
    gemm_experts_up(dl, T, dtok, dt, int(tiles.size()), dh, uint64_t(P) * FE, nullptr);
    gemm_experts_down(dh, uint64_t(P) * FE, dpair, dt, int(tiles.size()), dy, nullptr);
    std::vector<float> y(size_t(T) * K * LAT);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report(("grouped experts layer " + std::to_string(layer)).c_str(), rel(yref, y), 2e-3);
    // the int8 path (8-bit activations: the latents int8, H uint8, a scale per 32): rounding-level of the exact sums
    std::vector<float> latf(size_t(T) * LAT);
    for (size_t i = 0; i < latf.size(); ++i) latf[i] = bf(lat[i]);
    float* dlf = dev(latf);
    int8_t* dl8;
    float *dls, *dhs;
    uint8_t* dh8;
    cudaMalloc(&dl8, size_t(T) * LAT);
    cudaMalloc(&dls, size_t(T) * LAT / 8);
    cudaMalloc(&dh8, size_t(P) * FE);
    cudaMalloc(&dhs, size_t(P) * FE / 8);
    cudaMemset(dy, 0, size_t(T) * K * LAT * 4);
    quant8(dlf, LAT, dl8, dls, LAT, T, nullptr);
    gemm8_experts_up(dl8, dls, dtok, dt, int(tiles.size()), dh8, dhs, nullptr);
    gemm8_experts_down(dh8, dhs, dpair, dt, int(tiles.size()), dy, nullptr);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report(("grouped experts int8 layer " + std::to_string(layer)).c_str(), rel(yref, y), 3e-2);
    cudaFree(dlf), cudaFree(dl8), cudaFree(dls), cudaFree(dh8), cudaFree(dhs);
    cudaFree(r0), cudaFree(r1), cudaFree(dt), cudaFree(dtok), cudaFree(dpair), cudaFree(dl), cudaFree(dh), cudaFree(dy);
}

// int8 weights (absmax / 127 per 32 columns): the matvec and the matmul against the CPU on the same codes
// the 4-bit format of an MTP draft's head: the GPU's codes and scales equal the reference quantizer's, and its matvec
// the reference sums over the same 4-bit weights
static void test_q4(const Checkpoint& c, const std::string& name, int rows, int cols) {
    const uint16_t* W = reinterpret_cast<const uint16_t*>(c.get(name, DType::BF16, {rows, cols}).data);
    std::vector<uint8_t> q(size_t(rows) * cols / 2);
    std::vector<float> sc(size_t(rows) * cols / 32);
    auto code = [&](size_t i) { return int((q[i / 2] >> (4 * (i & 1))) & 15) - 8; };
    for (size_t b = 0; b < sc.size(); ++b) {
        float m = 0.f;
        for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(bf(W[b * 32 + i])));
        sc[b] = m / 7.f;
        for (int i = 0; i < 32; ++i) {
            int v = (sc[b] > 0 ? int(std::nearbyint(bf(W[b * 32 + i]) / sc[b])) : 0) + 8;
            q[(b * 32 + i) / 2] |= uint8_t(v << (4 * (i & 1)));
        }
    }
    std::vector<uint16_t> wh(W, W + size_t(rows) * cols);
    uint16_t* dw = dev(wh);
    uint8_t* dq;
    float* ds;
    cudaMalloc(&dq, q.size());
    cudaMalloc(&ds, sc.size() * 4);
    to_q4(dw, dq, ds, rows, cols, nullptr);
    std::vector<uint8_t> qg(q.size());
    std::vector<float> sg(sc.size());
    cudaMemcpy(qg.data(), dq, q.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sg.data(), ds, sc.size() * 4, cudaMemcpyDeviceToHost);
    report_exact(name + " q4 codes and scales", differ(qg, q) + differ(sg, sc));
    for (int T : {1, 3}) {
        std::vector<float> x(size_t(T) * cols);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(std::sin(0.37 * i));
        std::vector<double> ref(size_t(T) * rows);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < rows; ++r) {
                double a = 0;
                for (int k = 0; k < cols; ++k) {
                    const size_t i = size_t(r) * cols + k;
                    a += double(code(i)) * sc[i / 32] * x[size_t(t) * cols + k];
                }
                ref[size_t(t) * rows + r] = a;
            }
        if (perturb) x[0] += 1.f;
        float *dx = dev(x), *dy;
        cudaMalloc(&dy, size_t(T) * rows * 4);
        Mat m;
        m.fmt = Fmt::Q4, m.rows = rows, m.cols = cols, m.w = dq, m.f = ds;
        mv(m, dx, cols, dy, rows, T, nullptr);
        std::vector<float> y(size_t(T) * rows);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        report((name + " q4 matvec T=" + std::to_string(T)).c_str(), rel(ref, y), 1e-5);
        cudaFree(dx), cudaFree(dy);
    }
    cudaFree(dw), cudaFree(dq), cudaFree(ds);
}

static void test_q8(const Checkpoint& c, const std::string& name, int rows, int cols) {
    const uint16_t* W = reinterpret_cast<const uint16_t*>(c.get(name, DType::BF16, {rows, cols}).data);
    std::vector<int8_t> q(size_t(rows) * cols);
    std::vector<float> sc(size_t(rows) * cols / 32);
    // the scale search as k_to_q8 does it, its sums in the same xor-butterfly order; no group's squared error above
    // the plain max / 127 scale's
    size_t worse = 0;
    for (size_t b = 0; b < sc.size(); ++b) {
        float v[32], m = 0.f;
        for (int i = 0; i < 32; ++i) v[i] = bf(W[b * 32 + i]), m = std::max(m, std::fabs(v[i]));
        auto code = [](float x, float s) { return std::fmin(std::fmax(std::nearbyint(x / s), -127.f), 127.f); };
        auto sse = [&](float s) {
            float e[32];
            for (int i = 0; i < 32; ++i) {
                volatile float p = code(v[i], s) * s;
                volatile float d = v[i] - p;
                volatile float sq = d * d;
                e[i] = sq;
            }
            for (int o = 16; o; o >>= 1) {
                float n[32];
                for (int i = 0; i < 32; ++i) n[i] = e[i] + e[i ^ o];
                std::copy(n, n + 32, e);
            }
            return e[0];
        };
        float best = m / 127.f, err = INFINITY;
        for (int k = 0; m > 0.f && k <= Q8_STEPS; ++k) {
            volatile float pk = 0.01f * float(k);
            volatile float f = 1.f - pk;
            const float s = (m / 127.f) * f, e = sse(s);
            if (e < err) err = e, best = s;
        }
        worse += m > 0.f && err > sse(m / 127.f);
        sc[b] = best;
        for (int i = 0; i < 32; ++i) q[b * 32 + i] = int8_t(m > 0.f ? code(v[i], best) : 0.f);
    }
    report((name + " q8 scale search no worse than max / 127").c_str(), double(worse), 0.5);
    for (int T : {3, 50, 300}) {
        std::vector<float> x(size_t(T) * cols);
        std::vector<uint16_t> xb(2 * x.size(), 0);
        for (size_t i = 0; i < x.size(); ++i) xb[i] = to_bf(float(std::sin(0.37 * i))), x[i] = bf(xb[i]);
        std::vector<double> ref(size_t(T) * rows);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < rows; ++r) {
                double a = 0;
                for (int k = 0; k < cols; ++k)
                    a += double(q[size_t(r) * cols + k]) * sc[(size_t(r) * cols + k) / 32] * x[size_t(t) * cols + k];
                ref[size_t(t) * rows + r] = a;
            }
        if (perturb) x[0] += 1.f, xb[0] = to_bf(x[0]);
        std::vector<uint16_t> wh(W, W + size_t(rows) * cols);
        uint16_t* dw = dev(wh);
        int8_t* dq;
        float* ds;
        cudaMalloc(&dq, q.size());
        cudaMalloc(&ds, sc.size() * 4);
        to_q8(dw, dq, ds, rows, cols, nullptr);
        std::vector<int8_t> qg(q.size());
        cudaMemcpy(qg.data(), dq, q.size(), cudaMemcpyDeviceToHost);
        size_t diff = 0;
        for (size_t i = 0; i < q.size(); ++i) diff += qg[i] != q[i];
        float *dx = dev(x), *dy;
        uint16_t* dxb = dev(xb);
        cudaMalloc(&dy, size_t(T) * rows * 4);
        std::vector<float> y(size_t(T) * rows);
        Mat m;
        m.fmt = Fmt::Q8, m.rows = rows, m.cols = cols, m.w = dq, m.f = ds;
        if (T <= 8) {
            mv(m, dx, cols, dy, rows, T, nullptr);
        } else {
            GemmW g{WFmt::Q8, rows, cols, dq, nullptr, ds};
            gemm(g, dxb, cols, T, dy, rows, nullptr);
        }
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        std::string what = name + (T <= 8 ? " q8 matvec" : " q8 matmul") + (diff ? " (codes differ)" : "");
        report(what.c_str(), rel(ref, y) + double(diff), 1e-5);
        if (T > 8) {
            // the int8 path: the activations int8 a scale per 32, rounding-level of the exact sums
            int8_t* dx8;
            float* dxs;
            cudaMalloc(&dx8, x.size());
            cudaMalloc(&dxs, x.size() / 8);
            quant8(dx, cols, dx8, dxs, cols, T, nullptr);
            gemm8(GemmW{WFmt::Q8, rows, cols, dq, nullptr, ds, 1}, dx8, dxs, T, dy, rows, nullptr);
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            report((name + " q8 int8 matmul T=" + std::to_string(T)).c_str(), rel(ref, y), 2e-2);
            // the pipelined kernel sums as the one-stage one does: the same floats
            std::vector<float> y1(y.size());
            gemm8_simple(GemmW{WFmt::Q8, rows, cols, dq, nullptr, ds, 1}, dx8, dxs, T, dy, rows, nullptr);
            cudaMemcpy(y1.data(), dy, y1.size() * 4, cudaMemcpyDeviceToHost);
            report_exact(name + " q8 int8 pipelined = one-stage T=" + std::to_string(T), y1 != y);
            cudaFree(dx8), cudaFree(dxs);
        }
        cudaFree(dw), cudaFree(dq), cudaFree(ds), cudaFree(dx), cudaFree(dxb), cudaFree(dy);
    }
}

static double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
    return c & 0x80 ? -v : v;
}

// attention over a cache of E4M3 keys and values with a power-of-two scale per 128-value half (the halves' scales
// differ), against double-precision softmax attention over the dequantized cache: queries with every key (position
// 1000) and with TOPK selected keys (3000), decoding-sized calls (keys split) and longer ones (one pass)
// key selection: index scores of 1 to 12 queries over every earlier position against double, and the top
// 2,048 of them exactly the positions with the largest scores
static void test_select() {
    const int cap = 6000, pos = 5000;
    uint32_t seed = 777;
    auto rnd = [&] { return seed = seed * 1664525u + 1013904223u, seed >> 8; };
    std::vector<uint8_t> ik(size_t(cap) * ID);
    for (auto& x : ik) x = uint8_t(rnd() % 127) | uint8_t(rnd() & 0x80);
    std::vector<float> iks(cap);
    for (auto& x : iks) x = std::ldexp(1.f, -int(rnd() % 4) - 2);
    const AttnCache c{nullptr, nullptr, dev(ik), nullptr, nullptr, dev(iks), cap};
    int* dpos = dev(std::vector<int>{pos});
    for (int T : {1, 3, 6, 12}) {
        std::vector<float> qi(size_t(T) * IH * ID), wi(size_t(T) * IH);
        for (size_t i = 0; i < qi.size(); ++i) qi[i] = float(std::sin(0.71 * i + T));
        for (size_t i = 0; i < wi.size(); ++i) wi[i] = float(0.5 + 0.25 * std::cos(1.3 * i));
        std::vector<double> want(size_t(T) * cap, 0.0);
        std::vector<float> got(size_t(T) * cap, 0.f);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j <= pos + t; ++j) {
                double sc = 0;
                for (int h = 0; h < IH; ++h) {
                    double d = 0;
                    for (int i = 0; i < ID; ++i)
                        d += double(qi[(size_t(t) * IH + h) * ID + i]) * e4m3(ik[size_t(j) * ID + i]);
                    sc += wi[t * IH + h] * std::max(d, 0.0);
                }
                want[size_t(t) * cap + j] = sc * iks[j];
            }
        if (perturb) qi[7] += 1.f;
        float *dq = dev(qi), *dw = dev(wi), *dsc;
        int* dsel;
        cudaMalloc(&dsc, size_t(T) * cap * 4);
        cudaMemset(dsc, 0, size_t(T) * cap * 4);
        cudaMalloc(&dsel, size_t(T) * TOPK * 4);
        int* dwork;
        cudaMalloc(&dwork, TOPK_WORK_INTS * 4);
        cudaMemset(dwork, 0, TOPK_WORK_INTS * 4);
        index_scores(dq, dw, c, dpos, pos, T, dsc, cap, nullptr);
        topk(dsc, cap, dpos, T, dsel, dwork, nullptr);
        cudaMemcpy(got.data(), dsc, got.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<int> sel(size_t(T) * TOPK);
        cudaMemcpy(sel.data(), dsel, sel.size() * 4, cudaMemcpyDeviceToHost);
        report(("index scores, " + std::to_string(T) + " queries").c_str(), rel(want, got), 1e-5);
        int wrong = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int> order(pos + t + 1);
            for (int j = 0; j <= pos + t; ++j) order[j] = j;
            const float* g = got.data() + size_t(t) * cap;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return g[a] > g[b] || (g[a] == g[b] && a < b); });
            std::vector<int> mine(sel.begin() + size_t(t) * TOPK, sel.begin() + size_t(t + 1) * TOPK);
            std::sort(mine.begin(), mine.end());
            std::vector<int> top(order.begin(), order.begin() + TOPK);
            std::sort(top.begin(), top.end());
            const float cut = g[order[TOPK - 1]];
            for (int k = 0; k < TOPK; ++k)
                if (mine[k] != top[k] && g[mine[k]] != cut) ++wrong;
        }
        report_exact(("top 2,048 positions, " + std::to_string(T) + " queries").c_str(), uint64_t(wrong));
        cudaFree(dq), cudaFree(dw), cudaFree(dsc), cudaFree(dsel), cudaFree(dwork);
    }
    cudaFree(c.ik), cudaFree(c.iks), cudaFree(dpos);
}

static void test_attn() {
    const int cap = 4096;
    uint32_t seed = 12345;
    auto rnd = [&] { return seed = seed * 1664525u + 1013904223u, seed >> 8; };
    std::vector<uint8_t> k(size_t(cap) * AD), v(size_t(cap) * AD);
    std::vector<float> ks(size_t(cap) * 2), vs(size_t(cap) * 2);
    for (auto& x : k) x = uint8_t(rnd() % 127) | uint8_t(rnd() & 0x80);  // no NaN codes
    for (auto& x : v) x = uint8_t(rnd() % 127) | uint8_t(rnd() & 0x80);
    for (auto& x : ks) x = std::ldexp(1.f, -int(rnd() % 6) - 4);
    for (auto& x : vs) x = std::ldexp(1.f, -int(rnd() % 6) - 4);
    AttnCache c{dev(k), dev(v), nullptr, dev(ks), dev(vs), nullptr, cap};
    for (int pos : {40, 1000, 3000})
        for (int T : {2, 6, 9}) {
            std::vector<float> ax(size_t(T) * AXR);
            for (size_t i = 0; i < ax.size(); ++i) ax[i] = float(std::sin(0.37 * i + pos));
            std::vector<int> sel(size_t(T) * TOPK);
            for (int t = 0; t < T; ++t) {
                const int n = pos + t + 1;
                if (n <= TOPK) continue;
                std::vector<int> all(n);
                for (int j = 0; j < n; ++j) all[j] = j;
                for (int j = 0; j < TOPK; ++j) std::swap(all[j], all[j + rnd() % (n - j)]);
                std::sort(all.begin(), all.begin() + TOPK);
                std::copy(all.begin(), all.begin() + TOPK, sel.begin() + size_t(t) * TOPK);
            }
            std::vector<double> want(size_t(T) * AQ);
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < AH; ++h) {
                    const int n = std::min(pos + t + 1, TOPK);
                    const float* q = ax.data() + size_t(t) * AXR + h * AD;
                    std::vector<double> sc(n);
                    double mx = -1e300, z = 0;
                    for (int s = 0; s < n; ++s) {
                        const int j = pos + t + 1 <= TOPK ? s : sel[size_t(t) * TOPK + s];
                        double d = 0;
                        for (int i = 0; i < AD; ++i)
                            d += q[i] * e4m3(k[size_t(j) * AD + i]) * ks[size_t(j) * 2 + i / 128];
                        sc[s] = d / std::sqrt(double(AD)), mx = std::max(mx, sc[s]);
                    }
                    for (auto& x : sc) x = std::exp(x - mx), z += x;
                    for (int i = 0; i < AD; ++i) {
                        double o = 0;
                        for (int s = 0; s < n; ++s) {
                            const int j = pos + t + 1 <= TOPK ? s : sel[size_t(t) * TOPK + s];
                            o += sc[s] * e4m3(v[size_t(j) * AD + i]) * vs[size_t(j) * 2 + i / 128];
                        }
                        want[size_t(t) * AQ + h * AD + i] = o / z;
                    }
                }
            if (perturb) ax[3] += 1.f;
            float* dax = dev(ax);
            int* dsel = dev(sel);
            int* dpos = dev(std::vector<int>{pos});
            float *dout, *dpart;
            cudaMalloc(&dout, size_t(T) * AQ * 4);
            cudaMalloc(&dpart, ATTN_PART_FLOATS * 4);
            attn(dax, c, dsel, dpos, T, dout, dpart, nullptr);
            std::vector<float> got(size_t(T) * AQ);
            cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
            report(("attention at " + std::to_string(pos) + ", " + std::to_string(T) + " tokens").c_str(),
                   rel(want, got), 1e-5);
            cudaFree(dax), cudaFree(dsel), cudaFree(dpos), cudaFree(dout), cudaFree(dpart);
        }
    cudaFree(c.k), cudaFree(c.v), cudaFree(c.ks), cudaFree(c.vs);
}

// a grouped matmul's batches stay within PMAX pairs when one expert has more (a span past PMAX tokens): every pair in
// exactly one tile, in order, each tile within one expert and 64 pairs, each batch's tiles within max_rows of its base
static void test_batches() {
    const int ne = 16, max_rows = 8192;
    const int counts[ne] = {100, 0, 9000, 37, 8192, 1, 0, 64, 65, 300, 8191, 2, 0, 0, 5000, 3};
    std::vector<int> start(ne + 1, 0);
    std::vector<const void*> w(ne, nullptr);
    for (int e = 0; e < ne; ++e) {
        start[e + 1] = start[e] + counts[e];
        if (counts[e]) w[e] = reinterpret_cast<const void*>(uintptr_t(4096) * (e + 1));
    }
    std::vector<GemmTile> tiles(start[ne] / 64 + ne);
    std::vector<GemmBatch> batches;
    const int nt = plan_batches(start.data(), ne, w.data(), max_rows, tiles.data(), batches);
    uint64_t bad = 0;
    int next = 0, seen = 0;
    for (const GemmBatch& b : batches) {
        bad += b.tile0 != seen;
        for (int i = 0; i < b.ntiles; ++i) {
            const GemmTile& g = tiles[b.tile0 + i];
            const int lo = b.base + g.tok0, hi = b.base + g.end;
            const int e = int(std::upper_bound(start.begin(), start.end(), lo) - start.begin()) - 1;
            bad += lo != next || hi <= lo || hi - lo > 64 || g.end > max_rows || hi > start[e + 1] || g.w != w[e];
            next = hi;
        }
        seen += b.ntiles;
    }
    bad += next != start[ne] || seen != nt;
    report_exact("grouped matmul batches within PMAX pairs", bad);
}

// the pairs a decoding step gives the GPU from RAM: the expert in pinned host memory, pairs 1, 4 and 7 the GPU's (their
// outputs, and their CPU rows marked -1), the others' rows and CPU rows as they were; a step with no misses writes
// nothing
static void test_expert_ram(const std::vector<uint8_t>& grouped, const float* dx, const std::vector<double>& href,
                            const std::vector<double>& yref, const std::string& pre) {
    uint8_t* hs;
    const uint8_t** slots;
    cudaMallocHost(&hs, grouped.size());
    cudaMallocHost(&slots, K * sizeof(void*));
    std::memcpy(hs, grouped.data(), grouped.size());
    for (int p = 0; p < K; ++p) slots[p] = p % 3 == 1 ? hs : nullptr;
    const float mark = 7.f;
    std::vector<float> y0(size_t(K) * LAT, mark), y(size_t(K) * LAT), h(size_t(K) * FE);
    std::vector<int> cpu0(K, 5), cpu(K);
    float *dh, *dy = dev(y0);
    int* dc = dev(cpu0);
    cudaMalloc(&dh, size_t(K) * FE * 4);
    for (int misses : {0, 1}) {
        int* dn = dev(std::vector<int>{misses});
        experts_ram(slots, dn, dx, LAT, dh, dy, dc, K, nullptr);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(cpu.data(), dc, K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dn);
        std::vector<double> hg, yg;
        std::vector<float> hs_, ys_;
        int wrong = 0;
        for (int p = 0; p < K; ++p) {
            const bool gpu = misses && p % 3 == 1;
            wrong += cpu[p] != (gpu ? -1 : 5);
            for (int r = 0; r < LAT; ++r)
                if (gpu)
                    yg.push_back(yref[size_t(p) * LAT + r]), ys_.push_back(y[size_t(p) * LAT + r]);
                else
                    wrong += y[size_t(p) * LAT + r] != mark;
            for (int r = 0; gpu && r < FE; ++r)
                hg.push_back(href[size_t(p) * FE + r]), hs_.push_back(h[size_t(p) * FE + r]);
        }
        const std::string what = "expert " + pre + (misses ? " from RAM" : " from RAM, no misses");
        report((what + ": rows and CPU marks not its own (count)").c_str(), wrong, 0);
        if (misses) {
            report((what + " up").c_str(), rel(hg, hs_), 1e-5);
            report((what + " down").c_str(), rel(yg, ys_), 1e-5);
        }
    }
    cudaFreeHost(hs), cudaFreeHost(slots), cudaFree(dh), cudaFree(dy), cudaFree(dc);
}

static void test_expert(const Checkpoint& c, int layer, int e) {
    static const float lut[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    std::string pre = "layers." + std::to_string(layer) + ".experts." + std::to_string(e);
    const Tensor* t[4] = {&c.get(pre + ".w1.weight", DType::U8, {FE, LAT / 2}),
                          &c.get(pre + ".w1.weight_scale", DType::U8, {FE, LAT / 32}),
                          &c.get(pre + ".w2.weight", DType::U8, {LAT, FE / 2}),
                          &c.get(pre + ".w2.weight_scale", DType::U8, {LAT, FE / 32})};
    std::vector<uint8_t> slot;
    for (auto* x : t) slot.insert(slot.end(), x->data, x->data + x->bytes);
    auto deq = [&](const uint8_t* codes, const uint8_t* sc, int cols, int r, int k) {
        uint8_t b = codes[size_t(r) * cols / 2 + k / 2];
        float v = lut[k & 1 ? b >> 4 : b & 15];
        uint8_t ex = sc[size_t(r) * cols / 32 + k / 32];
        return v * (ex ? std::ldexp(1.f, int(ex) - 127) : std::ldexp(1.f, -127));
    };
    std::vector<float> x(size_t(K) * LAT);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.11 * i + 0.5);
    auto expert_ref = [&](const std::vector<float>& xin, std::vector<double>& href, std::vector<double>& yref) {
        href.assign(size_t(K) * FE, 0), yref.assign(size_t(K) * LAT, 0);
        for (int p = 0; p < K; ++p) {
            for (int r = 0; r < FE; ++r) {
                double a = 0;
                for (int k = 0; k < LAT; ++k)
                    a += deq(t[0]->data, t[1]->data, LAT, r, k) * xin[size_t(p / K) * LAT + k];
                double v = CLAMP * std::tanh(a / CLAMP);
                href[size_t(p) * FE + r] = v > 0 ? v * v : 0;
            }
            for (int r = 0; r < LAT; ++r) {
                double a = 0;
                for (int k = 0; k < FE; ++k) a += deq(t[2]->data, t[3]->data, FE, r, k) * href[size_t(p) * FE + k];
                yref[size_t(p) * LAT + r] = a;
            }
        }
    };
    std::vector<double> href, yref;
    expert_ref(x, href, yref);
    const std::vector<float> x0(x);  // before the negative control's change
    const std::vector<uint8_t> grouped = ram_copy(slot);
    uint8_t* ds = dev(grouped);
    std::vector<const uint8_t*> ptrs(K, ds);
    const uint8_t** dp = dev(ptrs);
    if (perturb) x[0] += 1.f;
    float* dx = dev(x);
    float *dh, *dy;
    cudaMalloc(&dh, size_t(K) * FE * 4);
    cudaMalloc(&dy, size_t(K) * LAT * 4);
    expert_up(dp, dx, LAT, dh, K, nullptr);
    expert_down(dp, dh, dy, K, nullptr);
    std::vector<float> h(size_t(K) * FE), y(size_t(K) * LAT);
    cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report(("expert " + pre + " up").c_str(), rel(href, h), 1e-5);
    report(("expert " + pre + " down").c_str(), rel(yref, y), 1e-5);
    test_expert_ram(grouped, dx, href, yref, pre);
    uint64_t zeros = 0;
    for (double v : href) zeros += v == 0;
    std::printf("expert %s: %.1f%% of the hidden values are zero\n", pre.c_str(), 100.0 * zeros / href.size());
    std::vector<float> yc(size_t(K) * LAT);
    std::vector<CpuJob> jobs;  // the K pairs as jobs of up to CpuJob::MAX tokens (one decode of each row for all)
    for (int p = 0; p < K; ++p) {
        if (jobs.empty() || jobs.back().n == CpuJob::MAX)
            jobs.push_back({{grouped.data(), grouped.data() + W1B, grouped.data() + DOWN}, 0, {}, {}});
        CpuJob& j = jobs.back();
        j.lat[j.n] = x.data() + size_t(p / K) * LAT;
        j.y[j.n++] = yc.data() + size_t(p) * LAT;
    }
    CpuExperts(8).run(jobs);
    // the CPU's up projection takes the latents as int8 per 32 values (max / 127): against the reference on those
    std::vector<float> xq(x0);
    for (size_t b = 0; b < xq.size(); b += 32) {
        float m = 0;
        for (size_t i = b; i < b + 32; ++i) m = std::max(m, std::fabs(xq[i]));
        for (size_t i = b; i < b + 32; ++i) xq[i] = m > 0 ? std::lrintf(xq[i] * (127.f / m)) * (m / 127.f) : 0.f;
    }
    std::vector<double> hq, yq;
    expert_ref(xq, hq, yq);
    report(("cpu expert " + pre + " (int8 latents)").c_str(), rel(yq, yc), 1e-5);
    std::printf("cpu expert %s: int8 latents vs fp32 rel err %.2e\n", pre.c_str(), rel(yref, yc));
    cudaFree(ds), cudaFree(dp), cudaFree(dx), cudaFree(dh), cudaFree(dy);
}

// a layer's experts: where they are in the checkpoint (appended to src) and the bytes of those at step multiples
static std::vector<std::vector<uint8_t>> store_layer(const Checkpoint& c, int layer, int step,
                                                     std::vector<std::array<Part, 4>>& src) {
    std::vector<std::vector<uint8_t>> want;
    for (int e = 0; e < NE; ++e) {
        std::string pre = "layers." + std::to_string(layer) + ".experts." + std::to_string(e);
        const Tensor* t[4] = {&c.get(pre + ".w1.weight", DType::U8, {FE, LAT / 2}),
                              &c.get(pre + ".w1.weight_scale", DType::U8, {FE, LAT / 32}),
                              &c.get(pre + ".w2.weight", DType::U8, {LAT, FE / 2}),
                              &c.get(pre + ".w2.weight_scale", DType::U8, {LAT, FE / 32})};
        src.push_back({Part{t[0]->dfd, t[0]->off, t[0]->bytes}, Part{t[1]->dfd, t[1]->off, t[1]->bytes},
                       Part{t[2]->dfd, t[2]->off, t[2]->bytes}, Part{t[3]->dfd, t[3]->off, t[3]->bytes}});
        if (e % step) continue;
        want.emplace_back();
        for (auto* x : t) want.back().insert(want.back().end(), x->data, x->data + x->bytes);
    }
    return want;
}

// the expert store, RAM for one layer's experts: a layer's experts read from the checkpoint and uploaded are the
// checkpoint's bytes; pushed out of VRAM after RAM dropped them (copied down) and wanted back at once, they come back
// whole (a regression: their uploads waited for a read that never came, and the store hung)
static void test_store(const Checkpoint& c) {
    const int R = 16, STEP = 32;
    std::vector<std::array<Part, 4>> src;
    auto a = store_layer(c, 5, STEP, src), b = store_layer(c, 41, STEP, src);
    if (perturb) a[3][SLOT / 2] ^= 1;
    uint8_t* pool;
    cudaMalloc(&pool, uint64_t(R) * SLOT);
    cudaStream_t s;
    cudaStreamCreate(&s);
    std::vector<uint32_t> uses(2 * NE, 0);
    auto in_vram = [&](Store& st, int key, const std::vector<uint8_t>& want) {
        const uint8_t* d = st.vram(key);
        if (!d) throw std::runtime_error("expert store: a promoted expert is not in VRAM");
        std::vector<uint8_t> got(SLOT);
        cudaMemcpy(got.data(), d, SLOT, cudaMemcpyDeviceToHost);
        return got != want;
    };
    auto settle = [&](Store& st) {
        auto done = std::async(std::launch::async, [&] {
            st.wait(s);
            cudaStreamSynchronize(s);
        });
        if (done.wait_for(std::chrono::seconds(30)) == std::future_status::timeout) {
            std::printf("store: uploads still not done after 30 s FAIL\n");
            std::fflush(stdout);
            std::_Exit(1);
        }
        done.get();
    };
    uint64_t ram_differ = 0, vram_differ = 0, back_differ = 0;
    {
        Store st(2 * NE, std::move(src), pool, R, 0, uint64_t(NE) * (SLOT + 4 * 4096), 4096, 8, uses.data());
        st.begin_step();
        for (int i = 0; i < R; ++i) st.prefetch_ram(i * STEP);
        for (int i = 0; i < R; ++i) ram_differ += std::memcmp(st.ram(i * STEP), ram_copy(a[i]).data(), SLOT) != 0;
        for (int i = 0; i < R; ++i) st.promote(i * STEP);
        settle(st);
        for (int i = 0; i < R; ++i) vram_differ += in_vram(st, i * STEP, ram_copy(a[i]));
        // the second layer streamed through RAM, as a prompt reads it (each expert in one read, the first layer's in
        // pieces), pushes out the first's copies (what VRAM holds goes first)
        st.begin_step();
        st.prefetch_layer(NE, 2 * NE);
        for (int e = 0; e < NE; e += STEP)
            ram_differ += std::memcmp(st.ram(NE + e), ram_copy(b[e / STEP]).data(), SLOT) != 0;
        for (int e = 0; e < NE; ++e) st.ram(NE + e);
        // hotter experts of the second layer take the VRAM slots, the first layer's copied down to RAM; then the
        // first layer's, hotter still, want them back before those copies are done
        st.begin_step();
        for (int i = 0; i < R; ++i) {
            for (int h = 0; h < 3; ++h) st.hit(NE + i * STEP);
            st.promote(NE + i * STEP);
        }
        st.begin_step();
        for (int i = 0; i < R; ++i) {
            for (int h = 0; h < 5; ++h) st.hit(i * STEP);
            st.promote(i * STEP);
        }
        settle(st);
        for (int i = 0; i < R; ++i) back_differ += in_vram(st, i * STEP, ram_copy(a[i]));
        std::printf("store: %llu experts copied down from VRAM\n", (unsigned long long)st.stats().demotions);
        if (st.stats().demotions == 0) ++fails;
    }
    report_exact("store RAM copies", ram_differ);
    report_exact("store VRAM copies", vram_differ);
    report_exact("store VRAM copies wanted back", back_differ);
    cudaStreamDestroy(s);
    cudaFree(pool);
}

// the GDP recurrence over a few tokens (state in, outputs, state out and the snapshots) against the same math in double
static void test_gdp(int T) {
    std::vector<float> conv(size_t(T) * GCONV), proj(size_t(T) * GPROJ), a_log(GH), dtb(GH), S(size_t(GH) * GK * GV);
    for (size_t i = 0; i < conv.size(); ++i) conv[i] = float(std::sin(0.37 * i + 0.1));
    for (size_t i = 0; i < proj.size(); ++i) proj[i] = float(std::sin(0.23 * i + 0.7));
    for (int h = 0; h < GH; ++h) a_log[h] = float(-1.0 + 0.1 * h), dtb[h] = float(0.05 * h - 0.5);
    for (size_t i = 0; i < S.size(); ++i) S[i] = float(0.01 * std::sin(0.11 * i));
    std::vector<double> Sr(S.begin(), S.end()), oref(size_t(T) * GO), snref(size_t(T - 1) * GH * GK * GV);
    auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    for (int h = 0; h < GH; ++h) {
        double* Sh = Sr.data() + size_t(h) * GK * GV;
        for (int t = 0; t < T; ++t) {
            const float* c = conv.data() + size_t(t) * GCONV;
            const float* p = proj.data() + size_t(t) * GPROJ + GCONV + GO;
            auto unit = [&](const float* x, double scale) {
                double ss = 0;
                for (int i = 0; i < GK; ++i) ss += double(x[i]) * x[i];
                std::vector<double> u(GK);
                for (int i = 0; i < GK; ++i) u[i] = x[i] / std::sqrt(ss + IEPS) * scale;
                return u;
            };
            const std::vector<double> q = unit(c + h * GK, 1.0 / std::sqrt(double(GK)));
            const double d = p[GH * NHH + h] + dtb[h], sp = d > 20 ? d : std::log1p(std::exp(d));
            const double g = std::exp(-std::exp(double(a_log[h])) * sp);
            for (int i = 0; i < GK * GV; ++i) Sh[i] *= g;
            for (int u = 0; u < NHH; ++u) {
                const std::vector<double> k = unit(c + GQ + (h * NHH + u) * GK, 1.0);
                const float* v = c + GQ + GKD + (h * NHH + u) * GV;
                const double beta = sig(p[h * NHH + u]);
                for (int jj = 0; jj < GV; ++jj) {
                    double pred = 0;
                    for (int r = 0; r < GK; ++r) pred += Sh[r * GV + jj] * k[r];
                    const double diff = beta * (v[jj] - pred);
                    for (int r = 0; r < GK; ++r) Sh[r * GV + jj] += k[r] * diff;
                }
            }
            for (int jj = 0; jj < GV; ++jj) {
                double a = 0;
                for (int r = 0; r < GK; ++r) a += Sh[r * GV + jj] * q[r];
                oref[size_t(t) * GO + h * GV + jj] = a;
            }
            if (t + 1 < T) std::copy(Sh, Sh + GK * GV, snref.begin() + (size_t(t) * GH + h) * GK * GV);
        }
    }
    if (perturb) conv[5] += 1.f;
    float *dc = dev(conv), *dp = dev(proj), *da = dev(a_log), *dd = dev(dtb), *dS = dev(S), *dout, *dsc, *dsn = nullptr;
    cudaMalloc(&dout, size_t(T) * GO * 4);
    cudaMalloc(&dsc, size_t(T) * GH * GSC * 4);
    if (T > 1) cudaMalloc(&dsn, snref.size() * 4);
    gdp_step(dc, dp, da, dd, dS, dout, dsc, T, nullptr, dsn);
    std::vector<float> o(size_t(T) * GO), S1(S.size()), sn(snref.size());
    cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(S1.data(), dS, S1.size() * 4, cudaMemcpyDeviceToHost);
    if (dsn) cudaMemcpy(sn.data(), dsn, sn.size() * 4, cudaMemcpyDeviceToHost);
    const std::string n = std::to_string(T) + " tokens";
    report(("gdp recurrence outputs, " + n).c_str(), rel(oref, o), 1e-4);
    report(("gdp recurrence state, " + n).c_str(), rel(Sr, S1), 1e-4);
    if (dsn) report(("gdp recurrence snapshots, " + n).c_str(), rel(snref, sn), 1e-4);
    cudaFree(dc), cudaFree(dp), cudaFree(da), cudaFree(dd), cudaFree(dS), cudaFree(dout), cudaFree(dsc), cudaFree(dsn);
}

// the vision encoder's first two blocks, its norm, merge and adapter on a 56 x 56 image against the same math in double
// (the GPU rounds activations to BF16, the model's own precision)
// image rows read from inside an image: the kept rows moved to the front, for every skip (0: as is)
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: m5test CHECKPOINT_DIR\n");
        return 2;
    }
    try {
        Checkpoint c(argv[1]);
        test_mv(c, "layers.5.attention.wq", AQ, E, 1);
        test_mv(c, "layers.5.attention.wq", AQ, E, 5);
        test_mv(c, "layers.5.shared_experts.w2", E, SH, 2);
        test_mv(c, "layers.1.ffn.ffn.w2", E, FD, 1);
        test_attn();
        test_select();
        for (int T : {1, 2, 7, 40}) test_gdp(T);
        test_vision(c);
        test_drop_rows();
        test_batches();
        test_expert(c, 5, 0);
        test_expert(c, 41, 311);
        test_gemm(c, "layers.5.shared_experts.w2", E, SH, 100);
        test_gemm(c, "layers.12.attention.wq", AQ, E, 70);
        test_grouped(c, 5);
        test_q8(c, "layers.0.attention.wq.weight", GQ, E);
        test_q8(c, "layers.0.attention.wo.weight", E, GO);
        test_q4(c, "layers.0.attention.wq.weight", GQ, E);
        test_mv_tokens(c, "layers.5.attention.wq", AQ, E);
        test_mv_tokens(c, "layers.5.shared_experts.w2", E, SH);
        test_c12(c, "layers.0.attention.wq.weight", GQ, E, true);
        test_c12(c, "layers.0.attention.wo.weight", E, GO, true);
        test_c12(c, "layers.5.routed_expert_down_proj.weight", LAT, E, false);
        test_c12(c, "output.weight", V, E, false);
        test_store(c);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "m5test: %s\n", ex.what());
        return 1;
    }
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
