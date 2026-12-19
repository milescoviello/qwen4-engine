#include "cpuexp.hpp"

#include <immintrin.h>

#include <chrono>
#include <cmath>
#include <stdexcept>

#include "geo.hpp"

namespace m5 {

using namespace geo;

namespace {

float e8m0(uint8_t e) {
    uint32_t u = e ? uint32_t(e) << 23 : 0x00400000u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// sums over a row of `cols` MXFP4 weights (16-byte blocks of 32, codes 2j | 2j+1 << 4) times each of N vectors x[t]:
// the row decoded once, each token's sum in the same order as alone (N fixed: the sums stay in registers)
template <int N>
void row_dots_n(const uint8_t* codes, const uint8_t* scales, const float* const* x, int cols, float* out) {
    // twice each E2M1 value (so they are integers), its sign in bit 3
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    __m256 acc[N];
#pragma GCC unroll 4
    for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < cols / 32; ++b) {
        __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + b * 16));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, lo4));                     // elements 2j
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), lo4));  // elements 2j + 1
        __m128i a = _mm_unpacklo_epi8(lo, hi), c = _mm_unpackhi_epi8(lo, hi);          // in element order
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)),
                     w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))),
                     w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)),
                     w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c, 8)));
        const __m256 sc = _mm256_set1_ps(0.5f * e8m0(scales[b]));
#pragma GCC unroll 4
        for (int t = 0; t < N; ++t) {
            const float* xb = x[t] + b * 32;
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), s);
            s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), s);
            acc[t] = _mm256_fmadd_ps(s, sc, acc[t]);
        }
    }
#pragma GCC unroll 4
    for (int t = 0; t < N; ++t) out[t] = hsum(acc[t]);
}

// 32 E2M1 codes (twice their values, as in row_dots_n) in element order as floats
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

// 0.5 * 2^(e - 127) of 8 E8M0 bytes (e = 0 as 2^-127, as e8m0)
inline __m256 scales8(const uint8_t* e) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e)));
    const __m256i bits = _mm256_blendv_epi8(_mm256_slli_epi32(v, 23), _mm256_set1_epi32(0x00400000),
                                            _mm256_cmpeq_epi32(v, _mm256_setzero_si256()));
    return _mm256_mul_ps(_mm256_castsi256_ps(bits), _mm256_set1_ps(0.5f));
}

// rows [r0, r0 + 32) of the grouped down projection times N tokens' hidden values, over the columns of mask only (a
// word a group): each group's column sums, then its row scales
template <int N>
void sparse_down_n(const uint8_t* down, const uint32_t* mask, const float* const* h, int r0, float* const* y) {
    for (int t = 0; t < N; ++t) std::memset(y[t] + r0, 0, 32 * sizeof(float));
    for (int g = 0; g < DG; ++g) {
        uint32_t m = mask[g];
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

void row_dots(const uint8_t* codes, const uint8_t* scales, const float* const* x, int n, int cols, float* out) {
    switch (n) {
        case 1:
            return row_dots_n<1>(codes, scales, x, cols, out);
        case 2:
            return row_dots_n<2>(codes, scales, x, cols, out);
        case 3:
            return row_dots_n<3>(codes, scales, x, cols, out);
        default:
            return row_dots_n<4>(codes, scales, x, cols, out);
    }
}

}  // namespace

void group_down_host(uint8_t* down) {
    thread_local std::vector<uint8_t> tmp;
    tmp.assign(down, down + DOWNB);
    const uint8_t *W = tmp.data(), *S = W + W2B;
    for (int g = 0; g < DG; ++g) {
        uint8_t* G = down + size_t(g) * GROUPB;
        for (int r = 0; r < LAT; ++r) G[r] = S[size_t(r) * DG + g];
        uint8_t* C = G + LAT;
        for (int rp = 0; rp < LAT / 2; ++rp) {
            const uint8_t* a = W + size_t(2 * rp) * (FE / 2) + g * 16;
            const uint8_t* b = a + FE / 2;
            for (int i = 0; i < 16; ++i) {
                C[(2 * i) * (LAT / 2) + rp] = uint8_t((a[i] & 15) | (b[i] << 4));
                C[(2 * i + 1) * (LAT / 2) + rp] = uint8_t((a[i] >> 4) | (b[i] & 0xf0));
            }
        }
    }
}

CpuExperts::CpuExperts(int threads) {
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

// rows taken in chunks as each thread is free (the cores differ in speed): every job's up rows, then their down rows,
// a job's down rows as soon as all of its own up rows are in (no barrier between the two)
void CpuExperts::part() {
    constexpr int UP = 128, DN = 64, UPC = FE / UP, DNC = LAT / DN;
    const int J = int(jobs_->size()), total = J * (UPC + DNC);
    for (int c = next_.fetch_add(1); c < total; c = next_.fetch_add(1)) {
        const bool up = c < J * UPC;
        const int j = up ? c / UPC : (c - J * UPC) / DNC, r0 = up ? c % UPC * UP : (c - J * UPC) % DNC * DN;
        const CpuJob& job = (*jobs_)[j];
        float* h = h_.data() + size_t(j) * CpuJob::MAX * FE;  // each token's up rows, FE apart
        float v[CpuJob::MAX];
        uint32_t* mask = mask_.data() + size_t(j) * DG;
        if (up) {
            uint32_t m[UP / 32] = {};
            for (int r = r0; r < r0 + UP; ++r) {
                row_dots(job.src[0] + size_t(r) * (LAT / 2), job.src[1] + size_t(r) * (LAT / 32), job.lat, job.n, LAT,
                         v);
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
            for (int r = r0; r < r0 + DN; r += 32) sparse_down(job.src[2], mask, hs, job.n, r, job.y);
        }
    }
}

// a worker spins for new work for about 2 ms (decoding steps come back fast), then sleeps until woken
void CpuExperts::work() {
    uint64_t seen = 0;
    for (;;) {
        auto t0 = std::chrono::steady_clock::now();
        int spins = 0;
        while (gen_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed)) {
            _mm_pause();
            if (++spins % 1024 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2)) {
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

void CpuExperts::run(const std::vector<CpuJob>& jobs) {
    if (jobs.empty()) return;
    jobs_ = &jobs;
    const int J = int(jobs.size());
    if (h_.size() < jobs.size() * CpuJob::MAX * FE) h_.resize(jobs.size() * CpuJob::MAX * FE);
    if (mask_.size() < jobs.size() * DG) mask_.resize(jobs.size() * DG);
    if (done_cap_ < J) up_done_ = std::make_unique<std::atomic<int>[]>(size_t(J)), done_cap_ = J;
    for (int j = 0; j < J; ++j) up_done_[j].store(0, std::memory_order_relaxed);
    next_.store(0, std::memory_order_relaxed);
    left_.store(int(threads_.size()), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> g(mu_);
        gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    while (left_.load(std::memory_order_acquire) > 0) _mm_pause();
}

}  // namespace m5
