// mgref: Muse Glimmer's exact reference on the CPU, from the GGUF's weights as stored (each row dequantized to fp32,
// sums in fp64): the logits of every position of a few tokens, the engine's correctness baseline.
// usage: mgref MODEL.gguf OUT.f32 TOKEN...   (OUT: [n][V] floats; MG_REF_DUMP=DIR: each block's output rows to
//        DIR/blk<l>.f32)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf.hpp"
#include "mg/deq.hpp"
#include "mg/geo.hpp"

namespace {

using namespace mg::geo;
using Vec = std::vector<double>;

const q4::GgufFile* G;

// y[t][r] = W[r] . x[t] for the n tokens (W a [rows][K] tensor), rows split over the threads
std::vector<Vec> mat(const std::string& name, const std::vector<Vec>& x) {
    const q4::TensorInfo& t = G->need(name);
    const int K = (int)t.shape[0];
    const int64_t rows = t.shape[1];
    std::vector<Vec> y(x.size(), Vec(rows));
    const int nth = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&, w] {
            std::vector<float> row(K);
            for (int64_t r = w; r < rows; r += nth) {
                mg::deq_row(t.type, G->data(t), K, r, row.data());
                for (size_t i = 0; i < x.size(); ++i) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += (double)row[k] * x[i][k];
                    y[i][r] = s;
                }
            }
        });
    for (auto& h : th) h.join();
    return y;
}

// MG_REF_DUMP: rows of one op of blocks 0 and 6 to DIR/op<l>_<op>.f32
void dump_op(int l, const char* op, const std::vector<Vec>& rows) {
    const char* dd = std::getenv("MG_REF_DUMP");
    if (dd == nullptr || (l != 0 && l != 6)) return;
    std::ofstream f(std::string(dd) + "/op" + std::to_string(l) + "_" + op + ".f32", std::ios::binary);
    for (const Vec& r : rows)
        for (double v : r) {
            const float x = (float)v;
            f.write(reinterpret_cast<const char*>(&x), 4);
        }
}

Vec vec(const std::string& name) {
    const q4::TensorInfo& t = G->need(name);
    std::vector<float> f(t.elems());
    mg::deq_row(t.type, G->data(t), (int)t.elems(), 0, f.data());
    return Vec(f.begin(), f.end());
}

void rms(Vec& x, const Vec* w, double eps, size_t off = 0, size_t n = 0) {
    if (n == 0) n = x.size();
    double ss = 0;
    for (size_t i = 0; i < n; ++i) ss += x[off + i] * x[off + i];
    const double s = 1.0 / std::sqrt(ss / n + eps);
    for (size_t i = 0; i < n; ++i) x[off + i] *= s * (w ? (*w)[i] : 1.0);
}

void rope(Vec& x, size_t off, int pos, double base) {
    for (int i = 0; i < HD / 2; ++i) {
        const double a = pos * std::pow(base, -2.0 * i / HD), c = std::cos(a), s = std::sin(a);
        const double x0 = x[off + 2 * i], x1 = x[off + 2 * i + 1];
        x[off + 2 * i] = x0 * c - x1 * s;
        x[off + 2 * i + 1] = x0 * s + x1 * c;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: mgref MODEL.gguf OUT.f32 TOKEN...\n");
        return 2;
    }
    try {
        q4::GgufFile g(argv[1]);
        G = &g;
        const int n = argc - 3;
        const double base = g.get_float("muse-glimmer.rope.freq_base"),
                     lscale = g.get_float("muse-glimmer.logit_scale"),
                     cap = g.get_float("muse-glimmer.final_logit_softcapping");
        std::vector<Vec> x(n, Vec(NE));
        {
            const q4::TensorInfo& e = g.need("token_embd.weight");
            std::vector<float> row(NE);
            for (int t = 0; t < n; ++t) {
                mg::deq_row(e.type, g.data(e), NE, std::atoi(argv[3 + t]), row.data());
                x[t].assign(row.begin(), row.end());
                rms(x[t], nullptr, EPS);
            }
        }
        // every block's K and V of every position ([l][t][KVD])
        std::vector<std::vector<Vec>> K(NL), Vv(NL);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            std::vector<Vec> h = x;
            const Vec an = vec(p + "attn_norm.weight");
            for (auto& r : h) rms(r, &an, EPS);
            dump_op(l, "attn_norm", h);
            std::vector<Vec> q = mat(p + "attn_q.weight", h), k = mat(p + "attn_k.weight", h),
                             v = mat(p + "attn_v.weight", h), gt = mat(p + "attn_gate.weight", h);
            {
                std::vector<Vec> qkg(n);
                for (int t = 0; t < n; ++t) {
                    qkg[t] = q[t];
                    qkg[t].insert(qkg[t].end(), k[t].begin(), k[t].end());
                    qkg[t].insert(qkg[t].end(), gt[t].begin(), gt[t].end());
                }
                dump_op(l, "q_k_gate", qkg);
                dump_op(l, "v", v);
            }
            const Vec qn = vec(p + "attn_q_norm.weight"), kn = vec(p + "attn_k_norm.weight");
            for (int t = 0; t < n; ++t) {
                for (int hh = 0; hh < QH; ++hh) {
                    rms(q[t], &qn, EPS, (size_t)hh * HD, HD);
                    if (!global(l)) rope(q[t], (size_t)hh * HD, t, base);
                }
                for (int hh = 0; hh < KVH; ++hh) {
                    rms(k[t], &kn, EPS, (size_t)hh * HD, HD);
                    if (!global(l)) rope(k[t], (size_t)hh * HD, t, base);
                }
            }
            K[l] = k;
            Vv[l] = v;
            std::vector<Vec> o(n, Vec(QD));
            for (int t = 0; t < n; ++t)
                for (int hh = 0; hh < QH; ++hh) {
                    const int g2 = hh / GQ, lo = global(l) ? 0 : std::max(0, t - WIN + 1);
                    std::vector<double> s(t + 1, -INFINITY);
                    double mx = -INFINITY;
                    for (int c = lo; c <= t; ++c) {
                        double d = 0;
                        for (int i = 0; i < HD; ++i) d += q[t][hh * HD + i] * k[c][g2 * HD + i];
                        s[c] = d / std::sqrt((double)HD);
                        mx = std::max(mx, s[c]);
                    }
                    double sum = 0;
                    for (int c = lo; c <= t; ++c) sum += (s[c] = std::exp(s[c] - mx));
                    for (int i = 0; i < HD; ++i) {
                        double a = 0;
                        for (int c = lo; c <= t; ++c) a += s[c] * v[c][g2 * HD + i];
                        o[t][hh * HD + i] = a / sum;
                    }
                }
            dump_op(l, "attention", o);
            for (int t = 0; t < n; ++t)
                for (int i = 0; i < QD; ++i) o[t][i] /= 1.0 + std::exp(-gt[t][i]);
            std::vector<Vec> ao = mat(p + "attn_output.weight", o);
            dump_op(l, "o", ao);
            const Vec pa = vec(p + "post_attention_norm.weight"), fnw = vec(p + "ffn_norm.weight"),
                      pf = vec(p + "post_ffw_norm.weight");
            for (int t = 0; t < n; ++t) {
                rms(ao[t], &pa, POST_EPS);
                for (int i = 0; i < NE; ++i) x[t][i] += ao[t][i];
            }
            dump_op(l, "post_attention", x);
            h = x;
            for (auto& r : h) rms(r, &fnw, EPS);
            std::vector<Vec> gg = mat(p + "ffn_gate.weight", h), uu = mat(p + "ffn_up.weight", h);
            for (int t = 0; t < n; ++t)
                for (int i = 0; i < FF; ++i) gg[t][i] = gg[t][i] / (1.0 + std::exp(-gg[t][i])) * uu[t][i];
            std::vector<Vec> dn = mat(p + "ffn_down.weight", gg);
            for (int t = 0; t < n; ++t) {
                rms(dn[t], &pf, POST_EPS);
                for (int i = 0; i < NE; ++i) x[t][i] += dn[t][i];
            }
            if (const char* dd = std::getenv("MG_REF_DUMP")) {
                std::ofstream df(std::string(dd) + "/blk" + std::to_string(l) + ".f32", std::ios::binary);
                for (int t = 0; t < n; ++t)
                    for (int i = 0; i < NE; ++i) {
                        const float v = (float)x[t][i];
                        df.write(reinterpret_cast<const char*>(&v), 4);
                    }
            }
            std::fprintf(stderr, "block %d\n", l);
        }
        const Vec on = vec("output_norm.weight");
        for (auto& r : x) rms(r, &on, EPS);
        std::vector<Vec> lg = mat("output.weight", x);
        std::ofstream f(argv[2], std::ios::binary);
        for (int t = 0; t < n; ++t) {
            std::vector<float> out(V);
            int best = 0;
            for (int i = 0; i < V; ++i) {
                out[i] = (float)(cap * std::tanh(lg[t][i] * lscale / cap));
                if (out[i] > out[best]) best = i;
            }
            f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize)V * 4);
            std::printf("%d %d %.5f\n", t, best, out[best]);
        }
        if (!f) throw std::runtime_error("cannot write the logits");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mgref: %s\n", e.what());
        return 1;
    }
    return 0;
}
