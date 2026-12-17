// q4gdn: the GDN conv over a prompt chunk (op_gdn_conv_chunk, token-parallel) against op_gdn_conv in Step mode (a
// thread a channel through every token) on random inputs: outputs and the state left bit for bit equal, for chunks of
// 512 and of lengths that end a run of tokens early, two sessions in one launch, and a host check of every output; then
// the speed of both; and the delta rule (op_gdn_step) against a double-precision host recurrence. With Q4_PERTURB an
// output of each is changed, which must fail.
//   q4gdn
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "bench.cuh"
#include "ops.cuh"

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); \
    } while (0)

using namespace q4::geo;

namespace {

template <class T>
T* dev(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

q4::StepRows* rows_dev(const int (&T)[MAXS], const int (&r0)[MAXS]) {
    q4::StepRows r{};
    for (int s = 0; s < MAXS; ++s) r.T[s] = T[s], r.r0[s] = r0[s];
    q4::StepRows* d;
    CK(cudaMalloc(&d, sizeof(r)));
    CK(cudaMemcpy(d, &r, sizeof(r), cudaMemcpyHostToDevice));
    return d;
}

double silu(double x) {
    return x / (1.0 + std::exp(-x));
}

// one case: sessions of lens[s] tokens back to back; returns the failures
int run_case(const std::vector<int>& lens, std::mt19937& rng, bool perturb, bool bench) {
    const int ns = (int)lens.size();
    int total = 0;
    for (int n : lens) total += n;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> qkvz((size_t)total * QKVZ), w((size_t)QKV * 4), st0((size_t)ns * 3 * QKV);
    for (auto& v : qkvz) v = nd(rng);
    for (auto& v : w) v = 0.5f * nd(rng);
    for (auto& v : st0) v = nd(rng);
    float *dq = dev(qkvz), *dw = dev(w), *oa, *ob;
    CK(cudaMalloc(&oa, (size_t)total * QKV * 4));
    CK(cudaMalloc(&ob, (size_t)total * QKV * 4));
    q4::SlotPtrs sa, sb;
    for (int s = 0; s < ns; ++s) {
        const std::vector<float> one(st0.begin() + (size_t)s * 3 * QKV, st0.begin() + (size_t)(s + 1) * 3 * QKV);
        sa.p[s] = dev(one);
        sb.p[s] = dev(one);
    }
    int T[MAXS] = {}, r0[MAXS] = {};
    for (int s = 0, at = 0; s < ns; at += lens[s], ++s) T[s] = lens[s], r0[s] = at;
    q4::StepRows* chunk_rows = rows_dev(T, r0);
    int maxT = 0;
    for (int n : lens) maxT = std::max(maxT, n);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    auto serial = [&](cudaStream_t s2) { q4::op_gdn_conv(dq, sa, dw, oa, q4::Recur::Step, chunk_rows, ns, s2); };
    serial(st);
    q4::op_gdn_conv_chunk(dq, sb, dw, ob, chunk_rows, maxT, ns, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> a = host(oa, (size_t)total * QKV), b = host(ob, (size_t)total * QKV);
    if (perturb) b[b.size() / 3] += 1e-3f;
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
    int bad_state = 0;
    for (int s = 0; s < ns; ++s) {
        std::vector<float> x = host(sa.p[s], 3 * QKV), y = host(sb.p[s], 3 * QKV);
        for (int i = 0; i < 3 * QKV; ++i) bad_state += std::memcmp(&x[i], &y[i], 4) != 0;
    }
    // every output against the host in double precision
    double worst = 0.0;
    for (int s = 0; s < ns; ++s)
        for (int t = 0; t < lens[s]; ++t)
            for (int c = 0; c < QKV; ++c) {
                auto in = [&](int u) {
                    return u >= 0 ? (double)qkvz[(size_t)(r0[s] + u) * QKVZ + c]
                                  : (double)st0[(size_t)s * 3 * QKV + (size_t)(3 + u) * QKV + c];
                };
                double acc = 0.0;
                for (int k = 0; k < 4; ++k) acc += (double)w[(size_t)c * 4 + k] * in(t - 3 + k);
                const double ref = silu(acc), got = b[(size_t)(r0[s] + t) * QKV + c];
                worst = std::max(worst, std::fabs(got - ref) / (1.0 + std::fabs(ref)));
            }
    const bool ok = bad == 0 && bad_state == 0 && worst < 1e-5;
    std::printf("%-16s outputs differing %d, state differing %d, worst vs host %.1e", "", bad, bad_state, worst);
    if (bench) {
        const double wus = q4bench::kernel_us(serial);
        const double cus = q4bench::kernel_us(
            [&](cudaStream_t s2) { q4::op_gdn_conv_chunk(dq, sb, dw, ob, chunk_rows, maxT, ns, s2); });
        std::printf("; serial %.1f us, token-parallel %.1f us", wus, cus);
    }
    std::printf("%s\n", ok ? "" : "  FAIL");
    for (int s = 0; s < ns; ++s) cudaFree(sa.p[s]), cudaFree(sb.p[s]);
    for (float* p : {dq, dw, oa, ob}) cudaFree(p);
    cudaFree(chunk_rows);
    cudaStreamDestroy(st);
    return ok ? 0 : 1;
}

// the delta rule (op_gdn_step, Step) over T tokens of one session against a double-precision host recurrence: outputs
// and the state left, each within 1e-4 of their RMS
int run_step(int T, std::mt19937& rng, bool perturb) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> conv((size_t)T * QKV), ba((size_t)T * 2 * VH), dt(VH), an(VH), S((size_t)VH * HD * HD);
    for (auto& v : conv) v = nd(rng);
    for (auto& v : ba) v = nd(rng);
    for (auto& v : dt) v = nd(rng);
    for (auto& v : an) v = -std::exp(0.5f * nd(rng));
    for (auto& v : S) v = 0.1f * nd(rng);
    float *dc = dev(conv), *db = dev(ba), *ddt = dev(dt), *da = dev(an), *dS = dev(S), *dout;
    CK(cudaMalloc(&dout, (size_t)T * VH * HD * 4));
    int Ts[MAXS] = {T}, r0[MAXS] = {};
    q4::StepRows* rows = rows_dev(Ts, r0);
    q4::SlotPtrs sp;
    sp.p[0] = dS;
    q4::op_gdn_step(dc, db, ddt, da, sp, dout, q4::Recur::Step, rows, 1, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> out = host(dout, (size_t)T * VH * HD), S1 = host(dS, S.size());
    if (perturb) out[out.size() / 2] += 1.0f;
    std::vector<double> Sd(S.begin(), S.end()), ref((size_t)T * VH * HD);
    for (int h = 0; h < VH; ++h) {
        const int kh = h % KH;
        double* Sh = Sd.data() + (size_t)h * HD * HD;
        for (int t = 0; t < T; ++t) {
            const float* cv = conv.data() + (size_t)t * QKV;
            double q[HD], k[HD], qs = 0, ks = 0;
            for (int i = 0; i < HD; ++i) {
                q[i] = cv[kh * HD + i], k[i] = cv[KH * HD + kh * HD + i];
                qs += q[i] * q[i], ks += k[i] * k[i];
            }
            for (int i = 0; i < HD; ++i)
                q[i] /= std::sqrt(qs + 1e-6) * std::sqrt((double)HD), k[i] /= std::sqrt(ks + 1e-6);
            const double beta = 1.0 / (1.0 + std::exp(-(double)ba[(size_t)t * 2 * VH + h]));
            const double al = (double)ba[(size_t)t * 2 * VH + VH + h] + dt[h];
            const double decay = std::exp((al > 20.0 ? al : std::log1p(std::exp(al))) * an[h]);
            for (int j = 0; j < HD; ++j) {
                double km = 0;
                for (int i = 0; i < HD; ++i) km += (Sh[i * HD + j] *= decay) * k[i];
                const double delta = (cv[2 * KH * HD + h * HD + j] - km) * beta;
                double o = 0;
                for (int i = 0; i < HD; ++i) o += (Sh[i * HD + j] += k[i] * delta) * q[i];
                ref[(size_t)t * VH * HD + h * HD + j] = o;
            }
        }
    }
    auto rel = [](const std::vector<float>& a, const std::vector<double>& b) {
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) num += (a[i] - b[i]) * (a[i] - b[i]), den += b[i] * b[i];
        return std::sqrt(num / den);
    };
    const double ro = rel(out, ref), rs = rel(S1, Sd);
    const bool ok = ro < 1e-4 && rs < 1e-4;
    const double us = q4bench::kernel_us(
        [&](cudaStream_t s2) { q4::op_gdn_step(dc, db, ddt, da, sp, dout, q4::Recur::Step, rows, 1, s2); });
    std::printf("delta rule, %d tokens: outputs %.1e, state %.1e of their RMS from the host; %.1f us%s\n", T, ro, rs,
                us, ok ? "" : "  FAIL");
    for (float* p : {dc, db, ddt, da, dS, dout}) cudaFree(p);
    cudaFree(rows);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    try {
        const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
        std::mt19937 rng(7);
        int failures = 0;
        const std::vector<std::vector<int>> cases = {{512}, {64}, {2}, {37}, {301, 75}};
        for (const auto& c : cases) {
            std::printf("sessions");
            for (int n : c) std::printf(" %d", n);
            std::printf(":\n");
            failures += run_case(c, rng, perturb && &c == &cases[0], &c == &cases[0]);
        }
        for (int T : {512, 16, 1}) failures += run_step(T, rng, perturb && T == 512);
        std::printf("%s\n", failures ? "FAIL" : "PASS");
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4gdn: %s\n", e.what());
        return 1;
    }
}
