#pragma once
#include <cuda_runtime.h>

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

#include "m5/st.hpp"

namespace m5check {

inline float bf(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float e4m3_round(float v) {
    float a = std::fabs(v);
    if (a >= 448.f) return std::copysign(448.f, v);
    int e = a < std::ldexp(1.f, -6) ? -6 : std::ilogb(a);
    float step = std::ldexp(1.f, e - 3);
    return std::copysign(std::nearbyint(a / step) * step, v);
}

template <class T>
inline T* dev(const std::vector<T>& h) {
    T* d;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

inline double rel(const std::vector<double>& ref, const std::vector<float>& got) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) num += (ref[i] - got[i]) * (ref[i] - got[i]), den += ref[i] * ref[i];
    return std::sqrt(num / den);
}

inline int fails = 0;
inline const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
inline void report(const char* what, double e, double tol) {
    std::printf("%-34s rel err %.3e %s\n", what, e, e <= tol ? "ok" : "FAIL");
    if (e > tol) ++fails;
}

inline uint16_t to_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}

inline void report_exact(const std::string& what, uint64_t differ) {
    std::printf("%-34s %llu differ %s\n", what.c_str(), (unsigned long long)differ, differ == 0 ? "ok" : "FAIL");
    if (differ) ++fails;
}

template <class T>
inline uint64_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    uint64_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

void test_drop_rows();
void test_vision(const m5::Checkpoint& c);
std::vector<uint8_t> ram_copy(std::vector<uint8_t> x);
void test_expert(const m5::Checkpoint& c, int layer, int e);
void test_store(const m5::Checkpoint& c);
void test_cold_by_prompt_pos(const m5::Checkpoint& c);
void test_free_ram_first(const m5::Checkpoint& c);
void test_huge_blocks();

}  // namespace m5check
