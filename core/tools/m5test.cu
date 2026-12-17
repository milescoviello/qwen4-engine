// m5test - the Mistral 5 kernels against a CPU reference on checkpoint weights: dense matvec (BF16, FP8), routed
// experts (MXFP4).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "m5/geo.hpp"
#include "m5/kern.cuh"
#include "m5/st.hpp"

using namespace m5;
using namespace m5::geo;

static float bf(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float e4m3_round(float v) {
    float a = std::fabs(v), best = 0.f;
    for (int e = 0; e < 16; ++e)
        for (int m = 0; m < 8; ++m) {
            if (e == 15 && m == 7) continue;
            float g = e == 0 ? (m / 8.f) * std::ldexp(1.f, -6) : (1 + m / 8.f) * std::ldexp(1.f, e - 7);
            if (std::fabs(g - a) < std::fabs(best - a) || (std::fabs(g - a) == std::fabs(best - a) && (m & 1) == 0))
                best = g;
        }
    return v < 0 ? -best : best;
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
    std::vector<double> href(size_t(K) * FE), yref(size_t(K) * LAT);
    for (int p = 0; p < K; ++p) {
        for (int r = 0; r < FE; ++r) {
            double a = 0;
            for (int k = 0; k < LAT; ++k) a += deq(t[0]->data, t[1]->data, LAT, r, k) * x[size_t(p / K) * LAT + k];
            double v = CLAMP * std::tanh(a / CLAMP);
            href[size_t(p) * FE + r] = v > 0 ? v * v : 0;
        }
        for (int r = 0; r < LAT; ++r) {
            double a = 0;
            for (int k = 0; k < FE; ++k) a += deq(t[2]->data, t[3]->data, FE, r, k) * href[size_t(p) * FE + k];
            yref[size_t(p) * LAT + r] = a;
        }
    }
    uint8_t* ds = dev(slot);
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
    cudaFree(ds), cudaFree(dp), cudaFree(dx), cudaFree(dh), cudaFree(dy);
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
        test_expert(c, 5, 0);
        test_expert(c, 41, 311);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "m5test: %s\n", ex.what());
        return 1;
    }
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
