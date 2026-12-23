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

namespace m5check {

void test_drop_rows() {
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

void test_vision(const Checkpoint& c) {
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

}  // namespace m5check
