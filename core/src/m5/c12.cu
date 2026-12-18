#include <stdexcept>

#include "c12.cuh"

namespace m5 {

namespace {

// one warp a block of 256 weights, eight a lane: the set of exponents the block uses (OR over the warp), each weight's
// rank in it, the table
__global__ void k_to_c12(const uint16_t* __restrict__ w, uint8_t* __restrict__ p, int64_t blocks, int* bad) {
    const int64_t b = int64_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    const uint64_t n = uint64_t(blocks) * 256;
    const uint4 q = reinterpret_cast<const uint4*>(w + b * 256)[lane];
    const uint32_t u[4] = {q.x, q.y, q.z, q.w};
    uint32_t v[8], e[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = j & 1 ? u[j / 2] >> 16 : u[j / 2] & 0xFFFFu;
        e[j] = (v[j] >> 7) & 0xFFu;
    }
    uint32_t set[8];
    int count = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t bits = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (int(e[j] >> 5) == g) bits |= 1u << (e[j] & 31);
        set[g] = __reduce_or_sync(0xFFFFFFFFu, bits);
        count += __popc(set[g]);
    }
    if (count > 16) {
        if (lane == 0) atomicOr(bad, 1);
        return;
    }
    uint32_t lo[2] = {0, 0}, nib = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int hi = int(e[j] >> 5);
        int rank = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            rank += g < hi ? __popc(set[g]) : g == hi ? __popc(set[g] & ((1u << (e[j] & 31)) - 1u)) : 0;
        nib |= uint32_t(rank) << (4 * j);
        lo[j / 4] |= (((v[j] >> 8) & 0x80u) | (v[j] & 0x7Fu)) << (8 * (j % 4));
    }
    reinterpret_cast<uint2*>(p + b * 256)[lane] = make_uint2(lo[0], lo[1]);
    reinterpret_cast<uint32_t*>(p + n + b * 128)[lane] = nib;
    if (lane < 16) {
        uint32_t x = 0;
        int k = lane;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int c = __popc(set[g]);
            if (k >= 0 && k < c) {
                uint32_t s = set[g];
                for (int i = 0; i < k; ++i) s &= s - 1u;
                x = uint32_t(g * 32 + __ffs(s) - 1);
            }
            k -= c;
        }
        p[n + n / 2 + b * 16 + lane] = uint8_t(x);
    }
}

// a thread per eight weights
__global__ void k_c12_to_bf16(const uint8_t* __restrict__ p, uint16_t* __restrict__ w, uint64_t n) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n / 8) return;
    uint32_t u[4];
    c12_decode8(reinterpret_cast<const uint2*>(p)[i], reinterpret_cast<const uint32_t*>(p + n)[i],
                reinterpret_cast<const uint4*>(p + n + n / 2)[i / 32], u);
    reinterpret_cast<uint4*>(w)[i] = make_uint4(u[0], u[1], u[2], u[3]);
}

}  // namespace

void to_c12(const uint16_t* w, uint8_t* p, int64_t rows, int cols, int* bad, cudaStream_t st) {
    if (cols % 256 != 0) throw std::runtime_error("to_c12: columns must be a multiple of 256");
    const int64_t blocks = rows * (cols / 256);
    k_to_c12<<<int((blocks + 7) / 8), 256, 0, st>>>(w, p, blocks, bad);
}

void c12_to_bf16(const uint8_t* p, uint16_t* w, int64_t rows, int cols, cudaStream_t st) {
    if (cols % 256 != 0) throw std::runtime_error("c12_to_bf16: columns must be a multiple of 256");
    const uint64_t n = uint64_t(rows) * cols;
    k_c12_to_bf16<<<int((n / 8 + 255) / 256), 256, 0, st>>>(p, w, n);
}

}  // namespace m5
