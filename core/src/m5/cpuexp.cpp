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

// sum over a row of `cols` MXFP4 weights (16-byte blocks of 32, codes 2j | 2j+1 << 4) times x
float row_dot(const uint8_t* codes, const uint8_t* scales, const float* x, int cols) {
    // twice each E2M1 value (so they are integers), its sign in bit 3
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 32; ++b) {
        __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + b * 16));
        __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, lo4));                     // elements 2j
        __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), lo4));  // elements 2j + 1
        __m128i a = _mm_unpacklo_epi8(lo, hi), c = _mm_unpackhi_epi8(lo, hi);          // in element order
        const float* xb = x + b * 32;
        __m256 s = _mm256_setzero_ps();
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), _mm256_loadu_ps(xb), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c, 8))), _mm256_loadu_ps(xb + 24),
                            s);
        acc = _mm256_fmadd_ps(s, _mm256_set1_ps(0.5f * e8m0(scales[b])), acc);
    }
    return hsum(acc);
}

}  // namespace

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

// rows of the current phase taken in chunks as each thread is free (the cores differ in speed): phase 0 the jobs' up
// rows, phase 1 their down rows (which need every up row of their job)
void CpuExperts::part() {
    const int phase = phase_.load(std::memory_order_acquire), rows = phase == 0 ? FE : LAT,
              chunk = phase == 0 ? 128 : 32;
    const int total = int(jobs_->size()) * rows;
    for (int c = next_.fetch_add(chunk); c < total; c = next_.fetch_add(chunk)) {
        const CpuJob& job = (*jobs_)[c / rows];
        float* h = h_.data() + size_t(c / rows) * FE;
        for (int r = c % rows; r < c % rows + chunk; ++r) {
            if (phase == 0) {
                float v =
                    row_dot(job.src[0] + size_t(r) * (LAT / 2), job.src[1] + size_t(r) * (LAT / 32), job.lat, LAT);
                v = CLAMP * std::tanh(v / CLAMP);
                h[r] = v > 0.f ? v * v : 0.f;
            } else {
                job.y[r] = row_dot(job.src[2] + size_t(r) * (FE / 2), job.src[3] + size_t(r) * (FE / 32), h, FE);
            }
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
    if (h_.size() < jobs.size() * FE) h_.resize(jobs.size() * FE);
    for (int phase = 0; phase < 2; ++phase) {
        phase_.store(phase, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        left_.store(int(threads_.size()), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> g(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        while (left_.load(std::memory_order_acquire) > 0) _mm_pause();
    }
}

}  // namespace m5
