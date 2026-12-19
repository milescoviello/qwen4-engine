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

using namespace m5;
using namespace m5::geo;

static float bf(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// nearest E4M3 value (ties to even), saturating at 448
static float e4m3_round(float v) {
    float a = std::fabs(v);
    if (a >= 448.f) return std::copysign(448.f, v);
    int e = a < std::ldexp(1.f, -6) ? -6 : std::ilogb(a);
    float step = std::ldexp(1.f, e - 3);
    return std::copysign(std::nearbyint(a / step) * step, v);
}

template <class T>
static T* dev(const std::vector<T>& h) {
    T* d;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

static double rel(const std::vector<double>& ref, const std::vector<float>& got) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) num += (ref[i] - got[i]) * (ref[i] - got[i]), den += ref[i] * ref[i];
    return std::sqrt(num / den);
}

static int fails = 0;
static const bool perturb = std::getenv("Q4_PERTURB") != nullptr;  // negative control: the GPU gets a changed input
static void report(const char* what, double e, double tol) {
    std::printf("%-34s rel err %.3e %s\n", what, e, e <= tol ? "ok" : "FAIL");
    if (e > tol) ++fails;
}

static uint16_t to_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}

static void report_exact(const std::string& what, uint64_t differ) {
    std::printf("%-34s %llu differ %s\n", what.c_str(), (unsigned long long)differ, differ == 0 ? "ok" : "FAIL");
    if (differ) ++fails;
}

template <class T>
static uint64_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    uint64_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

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
    for (int pos : {1000, 3000})
        for (int T : {2, 6}) {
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

// the GDP recurrence over a few tokens (state in, outputs and state out) against the same math in double
static void test_gdp() {
    const int T = 7;
    std::vector<float> conv(size_t(T) * GCONV), proj(size_t(T) * GPROJ), a_log(GH), dtb(GH), S(size_t(GH) * GK * GV);
    for (size_t i = 0; i < conv.size(); ++i) conv[i] = float(std::sin(0.37 * i + 0.1));
    for (size_t i = 0; i < proj.size(); ++i) proj[i] = float(std::sin(0.23 * i + 0.7));
    for (int h = 0; h < GH; ++h) a_log[h] = float(-1.0 + 0.1 * h), dtb[h] = float(0.05 * h - 0.5);
    for (size_t i = 0; i < S.size(); ++i) S[i] = float(0.01 * std::sin(0.11 * i));
    std::vector<double> Sr(S.begin(), S.end()), oref(size_t(T) * GO);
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
        }
    }
    if (perturb) conv[5] += 1.f;
    float *dc = dev(conv), *dp = dev(proj), *da = dev(a_log), *dd = dev(dtb), *dS = dev(S), *dout;
    cudaMalloc(&dout, size_t(T) * GO * 4);
    gdp_step(dc, dp, da, dd, dS, dout, T, nullptr, nullptr);
    std::vector<float> o(size_t(T) * GO), S1(S.size());
    cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(S1.data(), dS, S1.size() * 4, cudaMemcpyDeviceToHost);
    report("gdp recurrence outputs", rel(oref, o), 1e-4);
    report("gdp recurrence state", rel(Sr, S1), 1e-4);
    cudaFree(dc), cudaFree(dp), cudaFree(da), cudaFree(dd), cudaFree(dS), cudaFree(dout);
}

// the vision encoder's first two blocks, its norm, merge and adapter on a 56 x 56 image against the same math in double
// (the GPU rounds activations to BF16, the model's own precision)
// image rows read from inside an image: the kept rows moved to the front, for every skip (0: as is; a regression,
// skip 0 looped forever)
static void test_drop_rows() {
    const int n = 10, w = 3;
    uint64_t wrong = 0;
    for (int skip = 0; skip <= n; ++skip) {
        std::vector<float> h(n * w);
        for (int i = 0; i < n * w; ++i) h[i] = float(i);
        float* d = nullptr;
        cudaMalloc(&d, h.size() * 4);
        cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        m5::drop_rows(d, n, skip, w, nullptr);
        std::vector<float> got(h.size());
        cudaMemcpy(got.data(), d, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(d);
        for (int i = 0; i < (n - skip) * w; ++i) wrong += got[i] != float(i + skip * w);
    }
    report_exact("image rows dropped, every skip", wrong);
}

static void test_vision(const Checkpoint& c) {
    const int H = 56, Wd = 56, L = 2, P = Vision::P, D = Vision::D, NH = Vision::NH, HD = Vision::HD, FF = Vision::FF;
    const int ph = H / P, pw = Wd / P, n = ph * pw, cells = n / 4;
    std::vector<float> img(size_t(3) * H * Wd);
    for (int ch = 0; ch < 3; ++ch)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < Wd; ++x)
                img[(size_t(ch) * H + y) * Wd + x] = float(std::sin(0.07 * x + 0.11 * y + ch) * 1.5);
    auto w = [&](const std::string& name, std::vector<int64_t> shape) -> const Tensor& {
        return c.get(name, DType::BF16, shape);
    };
    auto at = [](const Tensor& t, size_t i) {
        const uint32_t u = uint32_t(reinterpret_cast<const uint16_t*>(t.data)[i]) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return double(f);
    };
    // Y[t][r] = sum_k W[r][k] X[t][k]
    auto mm = [&](const Tensor& W, int rows, int cols, const std::vector<double>& X, int T) {
        std::vector<double> Y(size_t(T) * rows);
        for (int r = 0; r < rows; ++r)
            for (int t = 0; t < T; ++t) {
                double a = 0;
                for (int k = 0; k < cols; ++k) a += at(W, size_t(r) * cols + k) * X[size_t(t) * cols + k];
                Y[size_t(t) * rows + r] = a;
            }
        return Y;
    };
    auto rmsn = [&](const std::vector<double>& X, const Tensor& g, int T) {
        std::vector<double> Y(X.size());
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int i = 0; i < D; ++i) ss += X[size_t(t) * D + i] * X[size_t(t) * D + i];
            const double inv = 1 / std::sqrt(ss / D + 1e-5);
            for (int i = 0; i < D; ++i) Y[size_t(t) * D + i] = X[size_t(t) * D + i] * inv * at(g, i);
        }
        return Y;
    };
    std::vector<double> patches(size_t(n) * 588);
    for (int p = 0; p < n; ++p)
        for (int k = 0; k < 588; ++k) {
            const int ch = k / 196, kh = k / 14 % 14, kw = k % 14;
            patches[size_t(p) * 588 + k] = img[(size_t(ch) * H + p / pw * P + kh) * Wd + p % pw * P + kw];
        }
    std::vector<double> x = rmsn(mm(w("vision_encoder.patch_conv.weight", {D, 3, P, P}), D, 588, patches, n),
                                 w("vision_encoder.ln_pre.weight", {D}), n);
    auto rope = [&](std::vector<double>& q) {
        for (int p = 0; p < n; ++p)
            for (int h = 0; h < NH; ++h)
                for (int i = 0; i < HD / 2; ++i) {
                    const int qq = HD / 4, k = i < qq ? 2 * i : 2 * (i - qq) + 1;
                    const double a = (i < qq ? p / pw : p % pw) * std::pow(10000.0, -2.0 * k / HD);
                    double& re = q[size_t(p) * D + h * HD + 2 * i];
                    double& im = q[size_t(p) * D + h * HD + 2 * i + 1];
                    const double r0 = re, i0 = im;
                    re = r0 * std::cos(a) - i0 * std::sin(a), im = r0 * std::sin(a) + i0 * std::cos(a);
                }
    };
    for (int l = 0; l < L; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        std::vector<double> h = rmsn(x, w(p + "attention_norm.weight", {D}), n);
        std::vector<double> q = mm(w(p + "attention.wq.weight", {D, D}), D, D, h, n);
        std::vector<double> k = mm(w(p + "attention.wk.weight", {D, D}), D, D, h, n);
        std::vector<double> v = mm(w(p + "attention.wv.weight", {D, D}), D, D, h, n);
        rope(q), rope(k);
        std::vector<double> o(size_t(n) * D);
        for (int hh = 0; hh < NH; ++hh)
            for (int i = 0; i < n; ++i) {
                std::vector<double> s(n);
                double m = -1e300, z = 0;
                for (int j = 0; j < n; ++j) {
                    double a = 0;
                    for (int d = 0; d < HD; ++d) a += q[size_t(i) * D + hh * HD + d] * k[size_t(j) * D + hh * HD + d];
                    s[j] = a / std::sqrt(double(HD)), m = std::max(m, s[j]);
                }
                for (int j = 0; j < n; ++j) z += s[j] = std::exp(s[j] - m);
                for (int d = 0; d < HD; ++d) {
                    double a = 0;
                    for (int j = 0; j < n; ++j) a += s[j] / z * v[size_t(j) * D + hh * HD + d];
                    o[size_t(i) * D + hh * HD + d] = a;
                }
            }
        std::vector<double> a = mm(w(p + "attention.wo.weight", {D, D}), D, D, o, n);
        for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
        h = rmsn(x, w(p + "ffn_norm.weight", {D}), n);
        std::vector<double> g = mm(w(p + "feed_forward.w1.weight", {FF, D}), FF, D, h, n);
        const std::vector<double> u = mm(w(p + "feed_forward.w3.weight", {FF, D}), FF, D, h, n);
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1 + std::exp(-g[i])) * u[i];
        a = mm(w(p + "feed_forward.w2.weight", {D, FF}), D, FF, g, n);
        for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
    }
    x = rmsn(x, w("pre_mm_projector_norm.weight", {D}), n);
    std::vector<double> mg(size_t(cells) * 4 * D);
    for (int cell = 0; cell < cells; ++cell)
        for (int e = 0; e < 4 * D; ++e) {
            const int ch = e / 4, kh = e / 2 % 2, kw = e % 2, bi = cell / (pw / 2), bj = cell % (pw / 2);
            mg[size_t(cell) * 4 * D + e] = x[size_t((2 * bi + kh) * pw + 2 * bj + kw) * D + ch];
        }
    std::vector<double> y = mm(w("patch_merger.merging_layer.weight", {D, 4 * D}), D, 4 * D, mg, cells);
    y = mm(w("vision_language_adapter.w_in.weight", {E, D}), E, D, y, cells);
    for (double& t : y) t = 0.5 * t * (1 + std::tanh(std::sqrt(2 / M_PI) * (t + 0.044715 * t * t * t)));
    const std::vector<double> ref = mm(w("vision_language_adapter.w_out.weight", {E, E}), E, E, y, cells);
    if (perturb)
        for (float& p : img) p += 1.f;
    Vision vis(c);
    uint8_t* work;
    float* out;
    cudaMalloc(&work, Vision::work_bytes(H, Wd));
    cudaMalloc(&out, size_t(cells) * E * 4);
    cudaStream_t st;
    cudaStreamCreate(&st);
    vis.encode(img.data(), H, Wd, work, out, st, L);
    std::vector<float> got(size_t(cells) * E);
    cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost);
    report("vision encoder (2 blocks, merge, adapter)", rel(ref, got), 3e-2);
    cudaStreamDestroy(st);
    cudaFree(work), cudaFree(out);
}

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
        test_gdp();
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
