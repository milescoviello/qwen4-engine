// q4mmg: the chunk matmuls against the window matmuls on real weights over many windows: IQ4_XS, IQ4_NL, Q5_K, Q8_0
// (fp16 tensor cores) equal up to rounding, BF16 and the mixes equal for each window; and the speed of both. With
// Q4_PERTURB one output is changed.
//   q4mmg MODEL.gguf
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench.cuh"
#include "gguf.hpp"
#include "hcmix.cuh"
#include "mmb.cuh"
#include "mmg.cuh"
#include "mmv.cuh"
#include "mq5.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4mmg MODEL.gguf\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    const int nwin = 37;  // a chunk of 592 tokens: whole blocks of 8 windows and a part one
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int failures = 0;
    std::printf("%-26s %6s %5s %6s %10s %12s %10s %8s %6s\n", "tensor", "rows", "K", "tokens", "rel/worst",
                "windows us", "chunk us", "GB/s", "%862");
    // token_embd (Q8_0) stands in for an 8-bit projection: its first 8192 rows
    for (const char* name : {"blk.0.ssm_out.weight", "blk.3.attn_q.weight", "blk.0.ffn_down_shexp.weight",
                             "blk.0.attn_qkv_gate.weight", "token_embd.weight"}) {
        const q4::TensorInfo& t = f.need(name);
        const bool q5 = t.type == q4::TensorType::Q5_K, nl = t.type == q4::TensorType::IQ4_NL,
                   q8 = t.type == q4::TensorType::Q8_0;
        if (!q5 && !nl && !q8 && t.type != q4::TensorType::IQ4_XS)
            throw std::runtime_error(std::string(name) + ": not IQ4_XS, IQ4_NL, Q5_K or Q8_0");
        const int K = (int)t.shape[0];
        const uint64_t rb = q8 ? (uint64_t)K / 32 * 34 : (uint64_t)K / 256 * (q5 ? 176 : nl ? 144 : 136);
        const int64_t rows = std::min<int64_t>((int64_t)(t.bytes / rb), q8 ? 8192 : INT64_MAX);
        const uint64_t wbytes = q5   ? q4::tiled_q5k_bytes(rows, K)
                                : nl ? q4::tiled_iq4nl_bytes(rows, K)
                                : q8 ? q4::tiled_q8_bytes(rows, K)
                                     : q4::tiled_iq4xs_bytes(rows, K);
        uint8_t *raw, *W;
        CK(cudaMalloc(&raw, rows * rb));
        CK(cudaMemcpy(raw, f.data(t), rows * rb, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&W, wbytes));
        if (q5)
            q4::tile_q5k(raw, rows, K, W, nullptr);
        else if (q8)
            q4::tile_q8(raw, rows, K, W, nullptr);
        else if (nl)
            q4::tile_iq4nl(raw, rows, K, W, nullptr);
        else
            q4::tile_iq4xs(raw, rows, K, W, nullptr);
        CK(cudaDeviceSynchronize());
        cudaFree(raw);
        const int T = nwin * 16;
        float *x, *yw, *yc, *sums;
        CK(cudaMalloc(&x, (size_t)T * K * 4));
        CK(cudaMalloc(&yw, (size_t)T * rows * 4));
        CK(cudaMalloc(&yc, (size_t)T * rows * 4));
        CK(cudaMalloc(&sums, (size_t)nwin * K / 2 * 4));
        std::vector<float> hx((size_t)T * K);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        // the window kernels on each window quantized, the chunk on the windows as fp16
        const size_t fw = q4::qact_frag_bytes(K) / 16, sw = q4::qact_scale_bytes(K) / 16;
        uint4* frag;
        float4* scale;
        uint2* half;
        CK(cudaMalloc(&frag, nwin * fw * 16));
        CK(cudaMalloc(&scale, nwin * sw * 16));
        CK(cudaMalloc(&half, (size_t)nwin * 2 * (K / 16) * 32 * 8));
        for (int w = 0; w < nwin; ++w) {
            q4::QAct q{frag + w * fw, scale + w * sw, 0, 0};
            q4::quantize_act(x + (size_t)w * 16 * K, 16, K, q, nullptr);
        }
        q4::prep_h(x, T, K, half, nullptr);
        auto windows = [&](cudaStream_t s) {
            for (int w = 0; w < nwin; ++w) {
                q4::QAct q{frag + w * fw, scale + w * sw, 16, K};
                if (q5)
                    q4::mmv_q5k(W, rows, K, q, yw + (size_t)w * 16 * rows, s);
                else if (q8)
                    q4::mmv_q8(W, rows, K, q, yw + (size_t)w * 16 * rows, s);
                else if (nl)
                    q4::mmv_iq4nl(W, rows, K, q, yw + (size_t)w * 16 * rows, s);
                else
                    q4::mmv_iq4xs(W, rows, K, q, yw + (size_t)w * 16 * rows, s);
            }
        };
        auto chunk = [&](cudaStream_t s) {
            if (q5)
                q4::mmh_q5k(W, rows, K, half, nwin, sums, yc, s);
            else if (q8)
                q4::mmh_q8(W, rows, K, half, nwin, yc, s);
            else if (nl)
                q4::mmh_iq4nl(W, rows, K, half, nwin, yc, s);
            else
                q4::mmh_iq4xs(W, rows, K, half, nwin, yc, s);
        };
        windows(nullptr);
        chunk(nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> a((size_t)T * rows), b((size_t)T * rows);
        CK(cudaMemcpy(a.data(), yw, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), yc, b.size() * 4, cudaMemcpyDeviceToHost));
        // fp16 against the window kernels: equal up to rounding, the whole and the worst value (of the outputs' RMS)
        double num = 0, den = 0, worst = 0;
        for (size_t i = 0; i < a.size(); ++i) den += (double)a[i] * a[i];
        const double rms = std::sqrt(den / a.size());
        if (perturb) b[b.size() / 2] += 10.0f * (float)rms;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - b[i];
            num += d * d;
            worst = std::max(worst, std::fabs(d) / rms);
        }
        const double rel = std::sqrt(num / den);
        const bool ok = std::isfinite(rel) && rel <= 3e-3 && worst <= 3e-2;
        const double wus = q4bench::kernel_us(windows), cus = q4bench::kernel_us(chunk);
        const double bytes = (double)wbytes;
        failures += !ok;
        std::printf("%-26s %6ld %5d %6d %6.1e/%6.1e %9.1f %10.1f %8.1f %5.0f%%%s\n", name, (long)rows, K, T, rel, worst,
                    wus, cus, bytes / (cus * 1e3), 100.0 * bytes / (cus * 1e3) / 862.0, ok ? "" : "  FAIL");
        for (void* p : {(void*)W, (void*)x, (void*)yw, (void*)yc, (void*)sums, (void*)frag, (void*)scale, (void*)half})
            cudaFree(p);
    }
    // BF16: the mixes' projections and beta/alpha
    for (const char* name :
         {"blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight", "blk.0.ssm_beta_alpha.weight"}) {
        const q4::TensorInfo& t = f.need(name);
        const int K = (int)t.shape[0];
        const int64_t rows = (int64_t)(t.bytes / (2ull * K));
        uint16_t* W;
        CK(cudaMalloc(&W, t.bytes));
        CK(cudaMemcpy(W, f.data(t), t.bytes, cudaMemcpyHostToDevice));
        const int T = nwin * 16;
        float *x, *yw, *yc, *scr;
        CK(cudaMalloc(&x, (size_t)T * K * 4));
        CK(cudaMalloc(&yw, (size_t)T * rows * 4));
        CK(cudaMalloc(&yc, (size_t)T * rows * 4));
        CK(cudaMalloc(&scr, std::max(q4::mmbg_scratch_floats(rows, K, nwin), q4::mmb_scratch_floats(rows, K)) * 4));
        std::vector<float> hx((size_t)T * K);
        for (auto& v : hx) v = nd(rng);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        const size_t fw = q4::bact_bytes(K) / 16;
        uint4 *fc, *fwin;
        CK(cudaMalloc(&fc, nwin * fw * 16));
        CK(cudaMalloc(&fwin, fw * 16));
        auto windows = [&](cudaStream_t s) {
            for (int w = 0; w < nwin; ++w) {
                q4::BAct a{fwin, 0, 0};
                q4::prep_bf16(x + (size_t)w * 16 * K, 16, K, a, s);
                q4::mmv_bf16(W, rows, K, a, yw + (size_t)w * 16 * rows, scr, s);
            }
        };
        auto chunk = [&](cudaStream_t s) {
            q4::prep_bf16_chunk(x, nwin, K, fc, s);
            q4::mmg_bf16(W, rows, K, fc, nwin, yc, scr, s);
        };
        windows(nullptr);
        chunk(nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> a((size_t)T * rows), b((size_t)T * rows);
        CK(cudaMemcpy(a.data(), yw, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), yc, b.size() * 4, cudaMemcpyDeviceToHost));
        if (perturb) b[b.size() / 2] += 1.0f;
        long diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
        const double wus = q4bench::kernel_us(windows), cus = q4bench::kernel_us(chunk);
        const double bytes = (double)t.bytes;
        failures += diff != 0;
        std::printf("%-26s %6ld %5d %6d %10ld %12.1f %10.1f %8.1f %5.0f%%%s\n", name, (long)rows, K, T, diff, wus, cus,
                    bytes / (cus * 1e3), 100.0 * bytes / (cus * 1e3) / 862.0, diff ? "  FAIL" : "");
        for (void* p : {(void*)W, (void*)x, (void*)yw, (void*)yc, (void*)scr, (void*)fc, (void*)fwin}) cudaFree(p);
    }
    // the mix over the chunk against hc_mix over each window: mixed and the inject logits the same
    {
        const std::string b = "blk.0.";
        auto up = [&](const std::string& n, size_t& bytes) {
            const q4::TensorInfo& t = f.need(b + n);
            void* d;
            CK(cudaMalloc(&d, t.bytes));
            CK(cudaMemcpy(d, f.data(t), t.bytes, cudaMemcpyHostToDevice));
            bytes = t.bytes;
            return d;
        };
        size_t nb, db, ub;
        const float* norm = (const float*)up("hc_attn_norm.weight", nb);
        const uint16_t* down = (const uint16_t*)up("hc_attn_down_inject.weight", db);
        const uint16_t* upw = (const uint16_t*)up("hc_attn_up.weight", ub);
        const int rows = (int)(db / (2ull * 8192)), T = nwin * 16;
        float *res, *mw, *mc, *lw, *lc;
        CK(cudaMalloc(&res, (size_t)T * 8192 * 4));
        CK(cudaMalloc(&mw, (size_t)T * 2048 * 4));
        CK(cudaMalloc(&mc, (size_t)T * 2048 * 4));
        CK(cudaMalloc(&lw, (size_t)T * rows * 4));
        CK(cudaMalloc(&lc, (size_t)T * rows * 4));
        std::vector<float> hr((size_t)T * 8192);
        for (auto& v : hr) v = nd(rng);
        CK(cudaMemcpy(res, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice));
        q4::HcScratch hs = q4::hc_alloc();
        q4::HcChunkScratch cs = q4::hc_chunk_alloc(T);
        auto windows = [&](cudaStream_t s) {
            for (int w = 0; w < nwin; ++w)
                q4::hc_mix(res + (size_t)w * 16 * 8192, norm, down, rows, upw, 16, hs, lw + (size_t)w * 16 * rows,
                           mw + (size_t)w * 16 * 2048, nullptr, nullptr, nullptr, 0, s);
        };
        auto chunk = [&](cudaStream_t s) { q4::hc_mix_chunk(res, norm, down, rows, upw, T, cs, lc, mc, s); };
        windows(nullptr);
        chunk(nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> a((size_t)T * 2048), c((size_t)T * 2048), la((size_t)T * rows), lb((size_t)T * rows);
        CK(cudaMemcpy(a.data(), mw, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c.data(), mc, c.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(la.data(), lw, la.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lb.data(), lc, lb.size() * 4, cudaMemcpyDeviceToHost));
        if (perturb) c[c.size() / 3] += 1.0f;
        long diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != c[i];
        for (size_t i = 0; i < la.size(); ++i) diff += la[i] != lb[i];
        const double wus = q4bench::kernel_us(windows), cus = q4bench::kernel_us(chunk);
        const double bytes = (double)(db + ub);
        failures += diff != 0;
        std::printf("%-26s %6d %5d %6d %10ld %12.1f %10.1f %8.1f %5.0f%%%s\n", "hc_mix (blk.0 attn)", rows, 8192, T,
                    diff, wus, cus, bytes / (cus * 1e3), 100.0 * bytes / (cus * 1e3) / 862.0, diff ? "  FAIL" : "");
        q4::hc_free(hs);
        q4::hc_chunk_free(cs);
        for (void* p : {(void*)norm, (void*)down, (void*)upw, (void*)res, (void*)mw, (void*)mc, (void*)lw, (void*)lc})
            cudaFree(p);
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
