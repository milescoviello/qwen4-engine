#include <cfloat>
#include <stdexcept>

#include "geo.hpp"
#include "kdev.cuh"
#include "kern.cuh"
#include "mma.cuh"

namespace m5 {

using namespace geo;

namespace {

constexpr int KB = E / 32, QUADS = KB / 4, FIT_STEPS = 24, WARPS = 8, GRID = 256;
constexpr float LEVEL0 = -1.5f;

// a tile's codes lie as the tensor core's A fragments: a thread's word holds its 16 of 16 rows x 32 columns, two bits
// each, so one 128-bit load brings a thread four 32-column blocks
struct Place {
    size_t word;
    int bit;
    size_t scale;
};
__device__ __forceinline__ Place place(int row, int kb, int c) {
    const int rr = row % ROUGH_TILE, g = rr & 7, hi = rr >> 3, t = (c & 15) >> 2;
    const size_t quad = size_t(row / ROUGH_TILE) * QUADS + kb / 4;
    return {(quad * 32 + g * 4 + t) * 4 + kb % 4, 8 * (c & 3) + 2 * ((c >> 4) * 2 + hi),
            ((quad * 8 + g) * 4 + kb % 4) * 2 + hi};
}

__global__ void k_to_rough(const uint16_t* w, uint32_t* codes, uint16_t* scales, int64_t blocks) {
    const int64_t b = int64_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    const float v = bf(w[b * 32 + lane]), m = warp_max(fabsf(v));
    const auto code = [&](float s) { return s > 0.f ? fminf(fmaxf(floorf(v / s), -2.f), 1.f) + 2.f : 0.f; };
    float best = 0.f, err = FLT_MAX;
    for (int k = 1; k <= FIT_STEPS; ++k) {
        const float s = bf(uint16_t(__float_as_uint(m * float(k) / FIT_STEPS) >> 16));
        const float d = v - (code(s) + LEVEL0) * s, e = warp_sum(d * d);
        if (e < err) err = e, best = s;
    }
    const Place p = place(int(b / KB), int(b % KB), lane);
    atomicOr(codes + p.word, uint32_t(code(best)) << p.bit);
    if (lane == 0) scales[p.scale] = uint16_t(__float_as_uint(best) >> 16);
}

template <int NC>
__global__ void __launch_bounds__(WARPS * 32)
    k_rough_scores(const uint4* __restrict__ codes, const uint4* __restrict__ scales, const int8_t* __restrict__ x,
                   const float* __restrict__ x_scale, float* __restrict__ y, int ys, int tiles) {
    constexpr int PAIRS = (NC + 1) / 2;
    __shared__ uint2 in[KB][NC][4];
    __shared__ float4 scale_shift[KB][PAIRS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int i = threadIdx.x; i < KB * NC * 4; i += blockDim.x) {
        const int kb = i / (NC * 4), n = (i / 4) % NC, q = i & 3;
        const int* p = reinterpret_cast<const int*>(x + size_t(n) * E + kb * 32);
        in[kb][n][q] = make_uint2(uint32_t(p[q]), uint32_t(p[4 + q]));
    }
    for (int i = threadIdx.x; i < KB * PAIRS; i += blockDim.x) {
        float v[4] = {};
        for (int c = 0; c < 2; ++c) {
            const int kb = i / PAIRS, n = 2 * (i % PAIRS) + c;
            if (n >= NC) continue;
            int sum = 0;
            for (int j = 0; j < 32; ++j) sum += x[size_t(n) * E + kb * 32 + j];
            v[c] = x_scale[n * KB + kb], v[2 + c] = LEVEL0 * float(sum) * v[c];
        }
        scale_shift[i / PAIRS][i % PAIRS] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    for (int tile = blockIdx.x * WARPS + warp; tile < tiles; tile += gridDim.x * WARPS) {
        const uint4 *cp = codes + size_t(tile) * QUADS * 32 + lane, *sp = scales + size_t(tile) * QUADS * 8 + g;
        uint4 next_c = __ldg(cp), next_s = __ldg(sp);
        float acc[4] = {};
        for (int q = 0; q < QUADS; ++q) {
            const uint4 c4 = next_c, s4 = next_s;
            if (q + 1 < QUADS) next_c = __ldg(cp + (q + 1) * 32), next_s = __ldg(sp + (q + 1) * 8);
            const uint32_t cw[4] = {c4.x, c4.y, c4.z, c4.w}, sw[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = q * 4 + j;
                uint32_t a[4], b[2] = {0u, 0u};
#pragma unroll
                for (int k = 0; k < 4; ++k) a[k] = (cw[j] >> (2 * k)) & 0x03030303u;
                if (g < NC) {
                    const uint2 v = in[kb][g][t];
                    b[0] = v.x, b[1] = v.y;
                }
                int r[4] = {};
                mma_i8<false>(r, a, b);
                if (t >= PAIRS) continue;
                const float4 f = scale_shift[kb][t];
                const float lo = bf(uint16_t(sw[j])), hi = bf(uint16_t(sw[j] >> 16));
                acc[0] += lo * (f.x * float(r[0]) + f.z);
                acc[1] += lo * (f.y * float(r[1]) + f.w);
                acc[2] += hi * (f.x * float(r[2]) + f.z);
                acc[3] += hi * (f.y * float(r[3]) + f.w);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n = 2 * t + (k & 1);
            if (n < NC) y[size_t(n) * ys + tile * ROUGH_TILE + g + 8 * (k >> 1)] = acc[k];
        }
    }
}

template <int NC>
void launch(const RoughMat& m, const int8_t* x, const float* x_scale, float* y, int ys, cudaStream_t st) {
    k_rough_scores<NC><<<GRID, WARPS * 32, 0, st>>>(reinterpret_cast<const uint4*>(m.codes),
                                                    reinterpret_cast<const uint4*>(m.scales), x, x_scale, y, ys,
                                                    m.rows / ROUGH_TILE);
}

}  // namespace

void to_rough(const uint16_t* w, const RoughMat& m, cudaStream_t st) {
    if (m.rows % ROUGH_TILE != 0) throw std::runtime_error("to_rough: rows a multiple of 16");
    const int64_t n = int64_t(m.rows) * KB;
    cudaMemsetAsync(m.codes, 0, size_t(n) * 8, st);
    k_to_rough<<<blocks(n, 8), 256, 0, st>>>(w, m.codes, m.scales, n);
}

void rough_scores(const RoughMat& m, const int8_t* x, const float* x_scale, float* y, int ys, int T, cudaStream_t st) {
    for (int t = 0; t < T; t += 4) {
        const int8_t* xt = x + size_t(t) * E;
        const float* st_x = x_scale + size_t(t) * KB;
        float* yt = y + size_t(t) * ys;
        const int n = T - t < 4 ? T - t : 4;
        if (n == 1)
            launch<1>(m, xt, st_x, yt, ys, st);
        else if (n == 2)
            launch<2>(m, xt, st_x, yt, ys, st);
        else if (n == 3)
            launch<3>(m, xt, st_x, yt, ys, st);
        else
            launch<4>(m, xt, st_x, yt, ys, st);
    }
}

}  // namespace m5
