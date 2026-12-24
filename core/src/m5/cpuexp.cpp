#include "cpuexp.hpp"

#include <cpuid.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "geo.hpp"

namespace m5 {

using namespace geo;

namespace {

float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// the table holds twice each E2M1 value, so codes decode to integers; scales8's 0.5 undoes it
inline void decode32(__m128i q, __m256 w[4]) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, lo4));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), lo4));
    const __m128i a = _mm_unpacklo_epi8(lo, hi), c = _mm_unpackhi_epi8(lo, hi);
    w[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
    w[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8)));
    w[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c));
    w[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c, 8)));
}

inline __m256 scales8(const uint8_t* e) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e)));
    const __m256i bits = _mm256_blendv_epi8(_mm256_slli_epi32(v, 23), _mm256_set1_epi32(0x00400000),
                                            _mm256_cmpeq_epi32(v, _mm256_setzero_si256()));
    return _mm256_mul_ps(_mm256_castsi256_ps(bits), _mm256_set1_ps(0.5f));
}

void quant_lat(const float* x, QLat& q) {
    for (int b = 0; b < LAT / 32; ++b) {
        const float* xb = x + b * 32;
        float m = 0.f;
        for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(xb[i]));
        const float inv = m > 0.f ? 127.f / m : 0.f;
        const int p = b / 2, half = (b & 1) * 16;
        int sums[4] = {};
        for (int i = 0; i < 32; ++i) {
            const int v = int(std::lrintf(xb[i] * inv));
            (i & 1 ? q.o[p] : q.e[p])[half + i / 2] = int8_t(v);
            sums[i / 8] += v;
        }
        for (int l = 0; l < 4; ++l) q.s[p][(b & 1) * 4 + l] = m / 127.f, q.corr[p][(b & 1) * 4 + l] = 12 * sums[l];
    }
}

template <int N>
void row_dots_q8(const uint8_t* codes, const uint8_t* scales, const QLat* const* x, float* out) {
    const __m256i lut = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0, 12, 13, 14, 15, 16,
                                         18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i lo4 = _mm256_set1_epi8(0x0f);
    alignas(32) float ws[LAT / 32];
    for (int i = 0; i < LAT / 32; i += 8) _mm256_store_ps(ws + i, scales8(scales + i));
    __m256 acc[N];
    for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
    for (int p = 0; p < LAT / 64; ++p) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + p * 32));
        const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, lo4));
        const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), lo4));
        const __m256 w =
            _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(ws[2 * p])), _mm_set1_ps(ws[2 * p + 1]), 1);
        for (int t = 0; t < N; ++t) {
            const QLat& xt = *x[t];
            __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lo,
                                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xt.e[p])));
            d = _mm256_dpbusd_avx_epi32(d, hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(xt.o[p])));
            d = _mm256_sub_epi32(d, _mm256_load_si256(reinterpret_cast<const __m256i*>(xt.corr[p])));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(w, _mm256_load_ps(xt.s[p])), acc[t]);
        }
    }
    for (int t = 0; t < N; ++t) out[t] = hsum(acc[t]);
}

void row_dots_q8(const uint8_t* codes, const uint8_t* scales, const QLat* const* x, int n, float* out) {
    switch (n) {
        case 1:
            return row_dots_q8<1>(codes, scales, x, out);
        case 2:
            return row_dots_q8<2>(codes, scales, x, out);
        case 3:
            return row_dots_q8<3>(codes, scales, x, out);
        default:
            return row_dots_q8<4>(codes, scales, x, out);
    }
}

// a group's nonzero columns sit LAT / 2 bytes apart in mask order, which no hardware prefetcher follows
inline void prefetch_group(const uint8_t* down, const uint32_t* mask, int g, int r0) {
    if (g >= DG) return;
    const uint8_t* G = down + size_t(g) * GROUPB;
    _mm_prefetch(reinterpret_cast<const char*>(G + r0), _MM_HINT_T0);
    for (uint32_t m = mask[g]; m; m &= m - 1)
        _mm_prefetch(reinterpret_cast<const char*>(G + LAT + size_t(__builtin_ctz(m)) * (LAT / 2) + r0 / 2),
                     _MM_HINT_T0);
}

template <int N>
void sparse_down_n(const uint8_t* down, const uint32_t* mask, const float* const* h, int r0, float* const* y) {
    for (int t = 0; t < N; ++t) std::memset(y[t] + r0, 0, 32 * sizeof(float));
    prefetch_group(down, mask, 0, r0);
    for (int g = 0; g < DG; ++g) {
        uint32_t m = mask[g];
        prefetch_group(down, mask, g + 1, r0);
        if (!m) continue;
        const uint8_t* G = down + size_t(g) * GROUPB;
        __m256 z[N][4];
        for (int t = 0; t < N; ++t)
            for (int i = 0; i < 4; ++i) z[t][i] = _mm256_setzero_ps();
        do {
            const int j = __builtin_ctz(m);
            m &= m - 1;
            __m256 w[4];
            decode32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(G + LAT + size_t(j) * (LAT / 2) + r0 / 2)), w);
            for (int t = 0; t < N; ++t) {
                const __m256 hv = _mm256_set1_ps(h[t][g * 32 + j]);
                for (int i = 0; i < 4; ++i) z[t][i] = _mm256_fmadd_ps(w[i], hv, z[t][i]);
            }
        } while (m);
        for (int i = 0; i < 4; ++i) {
            const __m256 sc = scales8(G + r0 + 8 * i);
            for (int t = 0; t < N; ++t) {
                float* o = y[t] + r0 + 8 * i;
                _mm256_storeu_ps(o, _mm256_fmadd_ps(z[t][i], sc, _mm256_loadu_ps(o)));
            }
        }
    }
}

void sparse_down(const uint8_t* down, const uint32_t* mask, const float* const* h, int n, int r0, float* const* y) {
    switch (n) {
        case 1:
            return sparse_down_n<1>(down, mask, h, r0, y);
        case 2:
            return sparse_down_n<2>(down, mask, h, r0, y);
        case 3:
            return sparse_down_n<3>(down, mask, h, r0, y);
        default:
            return sparse_down_n<4>(down, mask, h, r0, y);
    }
}

}  // namespace

inline void transpose16(__m128i x[16]) {
    __m128i a[16], b[16];
    for (int i = 0; i < 8; ++i)
        a[i] = _mm_unpacklo_epi8(x[2 * i], x[2 * i + 1]), a[i + 8] = _mm_unpackhi_epi8(x[2 * i], x[2 * i + 1]);
    for (int i = 0; i < 4; ++i) {
        b[i] = _mm_unpacklo_epi16(a[2 * i], a[2 * i + 1]), b[i + 4] = _mm_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
        b[i + 8] = _mm_unpacklo_epi16(a[8 + 2 * i], a[9 + 2 * i]);
        b[i + 12] = _mm_unpackhi_epi16(a[8 + 2 * i], a[9 + 2 * i]);
    }
    for (int q = 0; q < 4; ++q)
        for (int o = 0; o < 2; ++o) {
            a[4 * q + 2 * o] = _mm_unpacklo_epi32(b[4 * q + 2 * o], b[4 * q + 2 * o + 1]);
            a[4 * q + 2 * o + 1] = _mm_unpackhi_epi32(b[4 * q + 2 * o], b[4 * q + 2 * o + 1]);
        }
    for (int q = 0; q < 4; ++q)
        for (int h = 0; h < 2; ++h) {
            x[4 * q + 2 * h] = _mm_unpacklo_epi64(a[4 * q + h], a[4 * q + 2 + h]);
            x[4 * q + 2 * h + 1] = _mm_unpackhi_epi64(a[4 * q + h], a[4 * q + 2 + h]);
        }
}

void group_down_host(uint8_t* down) {
    thread_local std::vector<uint8_t> tmp;
    tmp.assign(down, down + DOWNB);
    group_down_part(tmp.data(), down, 0, DG);
}

void group_down_part(const uint8_t* rows, uint8_t* down, int g0, int g1) {
    const uint8_t *W = rows, *S = W + W2B;
    const __m128i m0f = _mm_set1_epi8(0x0f), mf0 = _mm_set1_epi8(char(0xf0));
    for (int g = g0; g < g1; ++g) {
        uint8_t* G = down + size_t(g) * GROUPB;
        for (int r = 0; r < LAT; ++r) G[r] = S[size_t(r) * DG + g];
        uint8_t* C = G + LAT;
        for (int rp0 = 0; rp0 < LAT / 2; rp0 += 16) {
            __m128i lo[16], hi[16];
            for (int k = 0; k < 16; ++k) {
                const uint8_t* a = W + size_t(2 * (rp0 + k)) * (FE / 2) + g * 16;
                const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
                const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + FE / 2));
                const __m128i e = _mm_or_si128(_mm_and_si128(x, m0f), _mm_slli_epi16(_mm_and_si128(y, m0f), 4));
                const __m128i o = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(x, 4), m0f), _mm_and_si128(y, mf0));
                lo[k] = _mm_unpacklo_epi8(e, o), hi[k] = _mm_unpackhi_epi8(e, o);
            }
            transpose16(lo);
            transpose16(hi);
            for (int j = 0; j < 16; ++j) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(C + size_t(j) * (LAT / 2) + rp0), lo[j]);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(C + size_t(j + 16) * (LAT / 2) + rp0), hi[j]);
            }
        }
    }
}

CpuExperts::CpuExperts(int threads) {
    if (!__builtin_cpu_supports("avxvnni")) throw std::runtime_error("CPU experts: the CPU has no AVX-VNNI");
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(c & bit_WAITPKG))
        throw std::runtime_error("CPU experts: the CPU has no WAITPKG (umwait)");
    for (int i = 0; i < threads; ++i) threads_.emplace_back([this] { work(); });
}

CpuExperts::~CpuExperts() {
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
}

// rows handed out in chunks as threads free up: the cores differ in speed; a down chunk spans a column's whole
// 64-byte line (128 rows), so no two threads fetch the same line
void CpuExperts::part() {
    constexpr int UP = 128, DN = 128, UPC = FE / UP, DNC = LAT / DN;
    const int J = int(jobs_->size()), total = J * (UPC + DNC);
    for (int c = next_.fetch_add(1); c < total; c = next_.fetch_add(1)) {
        const bool up = c < J * UPC;
        const int j = up ? c / UPC : (c - J * UPC) / DNC, r0 = up ? c % UPC * UP : (c - J * UPC) % DNC * DN;
        const CpuJob& job = (*jobs_)[j];
        float* h = h_.data() + size_t(j) * CpuJob::MAX * FE;
        float v[CpuJob::MAX];
        uint32_t* mask = mask_.data() + size_t(j) * DG;
        if (up) {
            const QLat* xq[CpuJob::MAX];
            for (int t = 0; t < job.n; ++t) xq[t] = &qlat_[size_t(j) * CpuJob::MAX + t];
            uint32_t m[UP / 32] = {};
            for (int r = r0; r < r0 + UP; ++r) {
                row_dots_q8(job.w1_codes + size_t(r) * (LAT / 2), job.w1_scales + size_t(r) * (LAT / 32), xq, job.n, v);
                for (int t = 0; t < job.n; ++t) {
                    const float u = v[t] > 0.f ? CLAMP * std::tanh(v[t] / CLAMP) : 0.f, hv = u * u;
                    h[size_t(t) * FE + r] = hv;
                    if (hv != 0.f) m[(r - r0) / 32] |= 1u << (r % 32);
                }
            }
            int read = 0;
            for (int q = 0; q < UP / 32; ++q) mask[r0 / 32 + q] = m[q], read += __builtin_popcount(m[q]);
            cols_read_.fetch_add(uint64_t(read), std::memory_order_relaxed);
            up_done_[j].fetch_add(1, std::memory_order_release);
        } else {
            while (up_done_[j].load(std::memory_order_acquire) < UPC) _mm_pause();
            const float* hs[CpuJob::MAX];
            for (int t = 0; t < job.n; ++t) hs[t] = h + size_t(t) * FE;
            for (int r = r0; r < r0 + DN; r += 32) sparse_down(job.grouped_down, mask, hs, job.n, r, job.y);
        }
    }
}

// a worker waits for new work for about 2 ms (decoding steps come back fast), then sleeps until woken; it waits in
// umwait's light sleep on gen_'s line, which the next job's store ends: as quick as spinning, without twelve cores at
// full power heating the GPU that shares their cooling
void CpuExperts::work() {
    uint64_t seen = 0;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        while (gen_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed)) {
            _umonitor(&gen_);
            if (gen_.load(std::memory_order_acquire) != seen) break;
            _umwait(0, __rdtsc() + 200000);
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2)) {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [&] { return stop_.load() || gen_.load() != seen; });
            }
        }
        if (stop_) return;
        seen = gen_.load(std::memory_order_acquire);
        part();
        left_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void nap_until(const volatile unsigned* w, unsigned want, uint64_t ticks) {
    _umonitor(const_cast<unsigned*>(w));
    if (*w != want) _umwait(1, __rdtsc() + ticks);
}

void CpuExperts::run(const std::vector<CpuJob>& jobs) {
    if (jobs.empty()) return;
    jobs_ = &jobs;
    const int J = int(jobs.size());
    if (h_.size() < jobs.size() * CpuJob::MAX * FE) h_.resize(jobs.size() * CpuJob::MAX * FE);
    if (mask_.size() < jobs.size() * DG) mask_.resize(jobs.size() * DG);
    if (qlat_.size() < jobs.size() * CpuJob::MAX) qlat_.resize(jobs.size() * CpuJob::MAX);
    for (int j = 0; j < J; ++j)
        for (int t = 0; t < jobs[j].n; ++t) quant_lat(jobs[j].lat[t], qlat_[size_t(j) * CpuJob::MAX + t]);
    if (done_cap_ < J) up_done_ = std::make_unique<std::atomic<int>[]>(size_t(J)), done_cap_ = J;
    for (int j = 0; j < J; ++j) up_done_[j].store(0, std::memory_order_relaxed);
    next_.store(0, std::memory_order_relaxed);
    left_.store(int(threads_.size()), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> g(mu_);
        gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    part();
    while (left_.load(std::memory_order_acquire) > 0) {
        _umonitor(&left_);
        if (left_.load(std::memory_order_acquire) > 0) _umwait(1, __rdtsc() + 20000);
    }
}

}  // namespace m5
