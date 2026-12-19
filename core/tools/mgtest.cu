// mgtest: Muse Glimmer's own kernels against plain CPU math: attention over a window's own keys and a ring or a whole
// cache (windowed and global, decoding windows and prompt chunks), the cache's writer, q/k preparation, the norms; with
// the model, a Q5_K and a Q6_K matrix of it through the window (int8) and prompt (fp16) matmuls against its rows.
// usage: mgtest [MODEL.gguf]
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "mg/deq.hpp"
#include "mg/kern.cuh"
#include "mmg.cuh"
#include "mmq.cuh"
#include "mmv.cuh"
#include "mq5.cuh"
#include "mq6.cuh"

namespace {

using namespace mg::geo;

int failures = 0;

void ok(bool c, const std::string& what) {
    std::printf("%s %s\n", c ? "pass" : "FAIL", what.c_str());
    if (!c) ++failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 16));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

std::vector<__half> randh(size_t n, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(nd(rng));
    return v;
}

// a cache of `ring` slots holding positions [0, pos) (position c at c % ring), the window's T new tokens, and the
// attention of every (token, head) against the CPU's
// staged: the prompt path that copies the keys older than the ring in pieces of `staged` positions (attention_staged)
void attn_case(int pos, int T, bool window, int ring, std::mt19937& rng, bool spill = false, int staged = 0) {
    const std::vector<__half> q = randh((size_t)T * QD, rng, 1.0f), k = randh((size_t)T * KVD, rng, 1.0f),
                              v = randh((size_t)T * KVD, rng, 1.0f);
    // every position's K and V; the cache gets the ones before pos in their slots
    const std::vector<__half> kall = randh((size_t)pos * KVD, rng, 1.0f), vall = randh((size_t)pos * KVD, rng, 1.0f);
    std::vector<__half> ck_((size_t)ring * KVD, __float2half(0.0f)), cv_ = ck_;
    for (int c = 0; c < pos; ++c)
        for (int i = 0; i < KVD; ++i) {
            ck_[(size_t)(c % ring) * KVD + i] = kall[(size_t)c * KVD + i];
            cv_[(size_t)(c % ring) * KVD + i] = vall[(size_t)c * KVD + i];
        }
    mg::KvLayer c;
    c.k = dev(ck_), c.v = dev(cv_), c.ring = ring;
    __half *hk = nullptr, *hv = nullptr;
    if (spill) {  // every position in mapped pinned memory, the ring only the newest
        ck(cudaHostAlloc(&hk, (size_t)pos * KVD * 2 + 16, cudaHostAllocMapped));
        ck(cudaHostAlloc(&hv, (size_t)pos * KVD * 2 + 16, cudaHostAllocMapped));
        std::copy(kall.begin(), kall.end(), hk);
        std::copy(vall.begin(), vall.end(), hv);
        ck(cudaHostGetDevicePointer((void**)&c.hk, hk, 0));
        ck(cudaHostGetDevicePointer((void**)&c.hv, hv, 0));
        c.host_k = hk, c.host_v = hv;
    }
    __half *dq = dev(q), *dk = dev(k), *dv = dev(v);
    float *part = nullptr, *out = nullptr;
    ck(cudaMalloc(&part, mg::attn_part_floats(T) * 4));
    ck(cudaMalloc(&out, (size_t)T * QD * 4));
    int* dpos = dev(std::vector<int>{pos});
    mg::Staging sg;
    if (staged > 0) {
        for (int b = 0; b < 2; ++b) {
            ck(cudaMalloc(&sg.k[b], (size_t)staged * KVD * 2));
            ck(cudaMalloc(&sg.v[b], (size_t)staged * KVD * 2));
            ck(cudaEventCreate(&sg.copied[b]));
            ck(cudaEventCreate(&sg.done[b]));
        }
        sg.positions = staged, sg.rows = T * QH;
        ck(cudaMalloc(&sg.part, (size_t)sg.rows * (HD + 2) * 4));
        ck(cudaMalloc(&sg.acc, (size_t)sg.rows * (HD + 2) * 4));
        ck(cudaStreamCreate(&sg.copy));
        ck(cudaEventCreate(&sg.ready));
        mg::attention_staged(dq, dk, dv, c, sg, dpos, pos, T, out, nullptr);
    } else {
        mg::attention(dq, dk, dv, c, dpos, T, window, mg::attn_splits(pos, T, window), part, out, nullptr);
    }
    ck(cudaDeviceSynchronize());
    const std::vector<float> got = host(out, (size_t)T * QD);
    auto K = [&](int cc, int g, int i) {
        return __half2float(cc >= pos ? k[((size_t)(cc - pos) * KVH + g) * HD + i]
                                      : kall[(size_t)cc * KVD + g * HD + i]);
    };
    auto Vv = [&](int cc, int g, int i) {
        return __half2float(cc >= pos ? v[((size_t)(cc - pos) * KVH + g) * HD + i]
                                      : vall[(size_t)cc * KVD + g * HD + i]);
    };
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < QH; ++h) {
            const int p = pos + t, g = h / GQ, lo = window ? std::max(0, p - WIN + 1) : 0;
            std::vector<double> s(p + 1);
            double mx = -1e300;
            for (int cc = lo; cc <= p; ++cc) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += __half2float(q[((size_t)t * QH + h) * HD + i]) * K(cc, g, i);
                s[cc] = d / std::sqrt((double)HD);
                mx = std::max(mx, s[cc]);
            }
            double sum = 0;
            for (int cc = lo; cc <= p; ++cc) sum += (s[cc] = std::exp(s[cc] - mx));
            for (int i = 0; i < HD; ++i) {
                double a = 0;
                for (int cc = lo; cc <= p; ++cc) a += s[cc] * Vv(cc, g, i);
                worst = std::max(worst, std::fabs(a / sum - got[((size_t)t * QH + h) * HD + i]));
            }
        }
    char name[160];
    std::snprintf(name, sizeof name, "attention pos %d T %d %s ring %d%s%s: largest difference %.2e", pos, T,
                  window ? "window" : "global", ring, spill ? " + host copy" : "", staged ? " staged" : "", worst);
    ok(worst < 4e-3, name);
    cudaFree(c.k), cudaFree(c.v), cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(part), cudaFree(out);
    if (staged > 0) {
        for (int b = 0; b < 2; ++b)
            cudaFree(sg.k[b]), cudaFree(sg.v[b]), cudaEventDestroy(sg.copied[b]), cudaEventDestroy(sg.done[b]);
        cudaFree(sg.part), cudaFree(sg.acc), cudaStreamDestroy(sg.copy), cudaEventDestroy(sg.ready);
    }
    if (spill) cudaFreeHost(hk), cudaFreeHost(hv);
}

void store_case(std::mt19937& rng) {
    const int ring = 2112, pos = 3000, T = 40;
    const std::vector<__half> k = randh((size_t)T * KVD, rng, 1.0f), v = randh((size_t)T * KVD, rng, 1.0f);
    mg::KvLayer c;
    c.ring = ring;
    ck(cudaMalloc(&c.k, (size_t)ring * KVD * 2));
    ck(cudaMalloc(&c.v, (size_t)ring * KVD * 2));
    __half *dk = dev(k), *dv = dev(v);
    int* dpos = dev(std::vector<int>{pos});
    mg::kv_store(dk, dv, c, dpos, T, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<__half> hk = host(c.k, (size_t)ring * KVD);
    bool same = true;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < KVD; ++i)
            same &= __half2float(hk[(size_t)((pos + t) % ring) * KVD + i]) == __half2float(k[(size_t)t * KVD + i]);
    ok(same, "kv_store: each position in its ring slot");
    cudaFree(c.k), cudaFree(c.v), cudaFree(dk), cudaFree(dv);
}

void prep_case(std::mt19937& rng) {
    const int T = 5, pos = 70000;
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> qkg((size_t)T * QKG), v((size_t)T * KVD), qn(HD), kn(HD);
    for (auto& x : qkg) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    for (auto& x : qn) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : kn) x = 1.0f + 0.1f * nd(rng);
    float *dqkg = dev(qkg), *dv = dev(v), *dqn = dev(qn), *dkn = dev(kn);
    __half *q, *k, *vh;
    ck(cudaMalloc(&q, (size_t)T * QD * 2));
    ck(cudaMalloc(&k, (size_t)T * KVD * 2));
    ck(cudaMalloc(&vh, (size_t)T * KVD * 2));
    const double base = 500000.0;
    for (int rope = 0; rope < 2; ++rope) {
        int* dpos = dev(std::vector<int>{pos});
        mg::qkv_prep(dqkg, dv, dqn, dkn, rope != 0, (float)base, dpos, T, q, k, vh, nullptr);
        ck(cudaDeviceSynchronize());
        const std::vector<__half> hq = host(q, (size_t)T * QD), hk = host(k, (size_t)T * KVD);
        double worst = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < QH + KVH; ++h) {
                const bool isq = h < QH;
                const float* src = &qkg[(size_t)t * QKG + (isq ? h * HD : QD + (h - QH) * HD)];
                const std::vector<float>& w = isq ? qn : kn;
                double ss = 0;
                for (int i = 0; i < HD; ++i) ss += (double)src[i] * src[i];
                const double s = 1.0 / std::sqrt(ss / HD + EPS);
                std::vector<double> y(HD);
                for (int i = 0; i < HD; ++i) y[i] = src[i] * s * w[i];
                if (rope)
                    for (int i = 0; i < HD / 2; ++i) {
                        const double a = (double)(pos + t) * std::pow(base, -2.0 * i / HD);
                        const double y0 = y[2 * i], y1 = y[2 * i + 1];
                        y[2 * i] = y0 * std::cos(a) - y1 * std::sin(a);
                        y[2 * i + 1] = y0 * std::sin(a) + y1 * std::cos(a);
                    }
                for (int i = 0; i < HD; ++i) {
                    const float g = isq ? __half2float(hq[((size_t)t * QH + h) * HD + i])
                                        : __half2float(hk[((size_t)t * KVH + h - QH) * HD + i]);
                    worst = std::max(worst, std::fabs(g - y[i]) / (std::fabs(y[i]) + 1e-2));
                }
            }
        ok(worst < 2e-3, std::string("qkv_prep ") + (rope ? "roped" : "unroped") + ": largest relative difference " +
                             std::to_string(worst));
    }
    cudaFree(dqkg), cudaFree(dv), cudaFree(dqn), cudaFree(dkn), cudaFree(q), cudaFree(k), cudaFree(vh);
}

void norm_case(std::mt19937& rng) {
    const int T = 3;
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> x((size_t)T * NE), y((size_t)T * NE), w(NE);
    for (auto& a : x) a = nd(rng);
    for (auto& a : y) a = nd(rng);
    for (auto& a : w) a = nd(rng);
    float *dx = dev(x), *dy = dev(y), *dw = dev(w), *o;
    ck(cudaMalloc(&o, x.size() * 4));
    mg::rms_norm(dx, dw, o, T, NE, EPS, nullptr);
    mg::post_add(dx, dy, dw, T, NE, POST_EPS, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<float> ho = host(o, x.size()), hx = host(dx, x.size());
    double w1 = 0, w2 = 0;
    for (int t = 0; t < T; ++t) {
        double sx = 0, sy = 0;
        for (int i = 0; i < NE; ++i)
            sx += (double)x[t * NE + i] * x[t * NE + i], sy += (double)y[t * NE + i] * y[t * NE + i];
        const double a = 1 / std::sqrt(sx / NE + EPS), b = 1 / std::sqrt(sy / NE + POST_EPS);
        for (int i = 0; i < NE; ++i) {
            w1 = std::max(w1, std::fabs(ho[t * NE + i] - x[t * NE + i] * a * w[i]));
            w2 = std::max(w2, std::fabs(hx[t * NE + i] - (x[t * NE + i] + y[t * NE + i] * b * w[i])));
        }
    }
    ok(w1 < 1e-4 && w2 < 1e-4,
       "rms_norm and post_add: largest differences " + std::to_string(w1) + " " + std::to_string(w2));
    cudaFree(dx), cudaFree(dy), cudaFree(dw), cudaFree(o);
}

// topk32 against a sort on the CPU, rows with ties
void topk_case(std::mt19937& rng) {
    const int rows = 3;
    std::uniform_int_distribution<int> ud(-5000, 5000);
    std::vector<float> x((size_t)rows * V);
    for (auto& v : x) v = 0.01f * (float)ud(rng);  // many equal values
    float *dx = dev(x), *sv, *vals;
    int32_t *si, *ids;
    ck(cudaMalloc(&sv, mg::topk_scratch(rows) * 4));
    ck(cudaMalloc(&si, mg::topk_scratch(rows) * 4));
    ck(cudaMalloc(&vals, rows * 32 * 4));
    ck(cudaMalloc(&ids, rows * 32 * 4));
    mg::topk32(dx, rows, sv, si, vals, ids, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<float> hv = host(vals, rows * 32);
    const std::vector<int32_t> hi = host(ids, rows * 32);
    bool same = true;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> o(V);
        for (int i = 0; i < V; ++i) o[i] = i;
        const float* xr = &x[(size_t)r * V];
        std::partial_sort(o.begin(), o.begin() + 32, o.end(),
                          [&](int a, int b) { return xr[a] > xr[b] || (xr[a] == xr[b] && a < b); });
        for (int j = 0; j < 32; ++j) same &= hi[r * 32 + j] == o[j] && hv[r * 32 + j] == xr[o[j]];
    }
    ok(same, "topk32: each row's 32 largest, ties to the lower index");
    cudaFree(dx), cudaFree(sv), cudaFree(si), cudaFree(vals), cudaFree(ids);
}

// a matrix of the model (its first `rows` rows) times T random activations: the window matmul (T <= 16 at a time) and
// the prompt matmul against fp64 sums of its dequantized rows
void matmul_case(const q4::GgufFile& g, const std::string& name, int rows, int T, std::mt19937& rng) {
    const q4::TensorInfo& t = g.need(name);
    const int K = (int)t.shape[0];
    const q4::BlockGeom bg = q4::block_geom(t.type);
    const uint64_t rb = (uint64_t)(K / bg.elems) * bg.bytes;
    std::vector<uint8_t> raw(g.data(t), g.data(t) + rows * rb);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)T * K);
    for (auto& v : x) v = nd(rng);
    uint8_t *draw = dev(raw), *tiled = nullptr;
    const bool q5 = t.type == q4::TensorType::Q5_K;
    const uint64_t tb = q5 ? q4::tiled_q5k_bytes(rows, K) : q4::tiled_q6k_bytes(rows, K);
    ck(cudaMalloc(&tiled, tb));
    if (q5)
        q4::tile_q5k(draw, rows, K, tiled, nullptr);
    else
        q4::tile_q6k(draw, rows, K, tiled, nullptr);
    float* dx = dev(x);
    float *yw, *yh, *sums;
    ck(cudaMalloc(&yw, (size_t)T * rows * 4));
    ck(cudaMalloc(&yh, (size_t)T * rows * 4));
    ck(cudaMalloc(&sums, (size_t)(T + 15) / 16 * K / 2 * 4));
    q4::QAct qa;
    ck(cudaMalloc(&qa.frag, q4::qact_frag_bytes(K)));
    ck(cudaMalloc(&qa.scale, q4::qact_scale_bytes(K)));
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int n = std::min(16, T - t0);
        q4::quantize_act(dx + (size_t)t0 * K, n, K, qa, nullptr);
        if (q5)
            q4::mmv_q5k(tiled, rows, K, qa, yw + (size_t)t0 * rows, nullptr);
        else
            q4::mmv_q6k(tiled, rows, K, qa, yw + (size_t)t0 * rows, nullptr);
    }
    uint2* frag;
    ck(cudaMalloc(&frag, (size_t)(T + 15) / 16 * 16 * K * 2));
    q4::prep_h(dx, T, K, frag, nullptr);
    if (q5)
        q4::mmh_q5k(tiled, rows, K, frag, (T + 15) / 16, sums, yh, nullptr);
    else
        q4::mmh_q6k(tiled, rows, K, frag, (T + 15) / 16, yh, nullptr);
    float* yq;
    uint2* qf;
    float2* qs;
    const int nw16 = (T + 15) / 16;
    ck(cudaMalloc(&yq, (size_t)nw16 * 16 * rows * 4));
    ck(cudaMalloc(&qf, (size_t)nw16 * 16 * K));
    ck(cudaMalloc(&qs, (size_t)nw16 * 16 * K / 32 * sizeof(float2)));
    q4::prep_q8(dx, T, K, false, qf, qs, nullptr);
    if (q5)
        q4::mmq_q5k(tiled, rows, K, qf, qs, nw16, yq, nullptr);
    else
        q4::mmq_q6k(tiled, rows, K, qf, qs, nw16, yq, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<float> hw = host(yw, (size_t)T * rows), hh = host(yh, (size_t)T * rows),
                             hq = host(yq, (size_t)T * rows);
    double ew = 0, eh = 0, eq = 0, scale = 0;
    std::vector<float> row(K);
    for (int r = 0; r < rows; ++r) {
        mg::deq_row(t.type, raw.data(), K, r, row.data());
        for (int tt = 0; tt < T; ++tt) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)row[k] * x[(size_t)tt * K + k];
            scale = std::max(scale, std::fabs(s));
            ew = std::max(ew, std::fabs(s - hw[(size_t)tt * rows + r]));
            eh = std::max(eh, std::fabs(s - hh[(size_t)tt * rows + r]));
            eq = std::max(eq, std::fabs(s - hq[(size_t)tt * rows + r]));
        }
    }
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "%s (%s, %d rows, %d tokens): window %.2e, prompt fp16 %.2e, prompt int8 %.2e of %.2f", name.c_str(),
                  q5 ? "Q5_K" : "Q6_K", rows, T, ew / scale, eh / scale, eq / scale, scale);
    ok(ew / scale < 1e-3 && eh / scale < 4e-3 && eq / scale < 3e-2, buf);
    cudaFree(draw), cudaFree(tiled), cudaFree(dx), cudaFree(yw), cudaFree(yh), cudaFree(sums), cudaFree(qa.frag),
        cudaFree(qa.scale), cudaFree(frag), cudaFree(yq), cudaFree(qf), cudaFree(qs);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::mt19937 rng(7);
        norm_case(rng);
        prep_case(rng);
        store_case(rng);
        topk_case(rng);
        attn_case(0, 1, true, 2112, rng);
        attn_case(37, 1, false, 4096, rng);
        attn_case(5000, 1, true, 2112, rng);    // the ring wrapped
        attn_case(5000, 16, true, 2112, rng);   // a verification window
        attn_case(3000, 16, false, 3016, rng);  // global, splits
        attn_case(2100, 9, false, 4096, rng);
        attn_case(4500, 300, true, 4096, rng);  // a prompt chunk over the window
        attn_case(700, 300, false, 1000, rng);  // a prompt chunk, global
        attn_case(0, 200, true, 2112, rng);     // a first chunk
        attn_case(100, 520, true, 2112, rng);   // past 512 rows: one split, no partial rows (a regression: refused)
        attn_case(100, 520, false, 1024, rng);  // the same, global
        attn_case(6000, 16, false, 1024, rng, true);  // global past the VRAM ring: the oldest from the host copy
        attn_case(5000, 300, false, 1024, rng, true);
        // the prompt path staging the older keys: pieces that end inside a tile, a last short piece, past 512 rows
        attn_case(5000, 300, false, 1024, rng, true, 700);
        attn_case(2500, 40, false, 1024, rng, true, 1000);
        attn_case(3000, 600, false, 1024, rng, true, 4096);
        attn_case(6000, 16, false, 1024, rng, true, 1000);  // a decoding window past the ring, its pieces split
        attn_case(9000, 1, false, 1024, rng, true, 4096);
        if (argc > 1) {
            q4::GgufFile g(argv[1]);
            matmul_case(g, "blk.10.attn_q.weight", 256, 40, rng);
            matmul_case(g, "blk.0.ffn_down.weight", 256, 40, rng);
            matmul_case(g, "blk.0.attn_v.weight", 256, 9, rng);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mgtest: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures ? "mgtest: FAILED" : "mgtest: all passed");
    return failures ? 1 : 0;
}
