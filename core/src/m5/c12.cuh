// c12.cuh - BF16 matrices in 12.5 bits a weight, exactly. Each block of 256 weights keeps its distinct exponents (at
// most 16, which every block of the checkpoint meets) in a table; each weight keeps its sign and mantissa (a byte) and
// the index of its exponent in the table (a nibble). A matrix [rows][cols], cols a multiple of 256, is three planes in
// one allocation: the bytes [rows * cols], the nibbles [rows * cols / 2] (weight 2i in the low half of byte i), then
// the tables [rows * cols / 256][16] (ascending exponents, unused entries 0).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace m5 {

/// the allocation of a [rows][cols] matrix: 1 + 1/2 + 1/16 bytes a weight
constexpr uint64_t c12_bytes(uint64_t rows, uint64_t cols) {
    return rows * cols / 16 * 25;
}

/// w (BF16 [rows][cols]) into p; *bad (device) is set nonzero if a block has more than 16 distinct exponents
void to_c12(const uint16_t* w, uint8_t* p, int64_t rows, int cols, int* bad, cudaStream_t st);
/// p back to BF16 [rows][cols]
void c12_to_bf16(const uint8_t* p, uint16_t* w, int64_t rows, int cols, cudaStream_t st);

#ifdef __CUDACC__
/// the exponents of four weights (bytes, the first lowest): their four nibbles n looked up in the block's table
__device__ __forceinline__ uint32_t c12_exp4(uint4 tab, uint32_t n) {
    const uint32_t sel = n & 0x7777u;
    const uint32_t lo = __byte_perm(tab.x, tab.y, sel), hi = __byte_perm(tab.z, tab.w, sel);
    uint32_t h = (n >> 3) & 0x1111u;  // entries 8-15: bit 3 of each nibble, moved to the bottom of its byte
    h = (h & 1u) | ((h & 0x10u) << 4) | ((h & 0x100u) << 8) | ((h & 0x1000u) << 12);
    const uint32_t m = h * 0xFFu;
    return (lo & ~m) | (hi & m);
}

/// weights 2J and 2J+1 of four as a BF16 pair (the first in the low half): b their sign-mantissa bytes, e exponents
template <int J>
__device__ __forceinline__ uint32_t c12_pair(uint32_t b, uint32_t e) {
    constexpr uint32_t sel = J ? 0x4342u : 0x4140u;  // bytes 2J, 2J+1 into the low byte of each half
    const uint32_t t = __byte_perm(b, 0u, sel), x = __byte_perm(e, 0u, sel);
    return ((t & 0x00800080u) << 8) | (x << 7) | (t & 0x007F007Fu);
}

/// eight consecutive weights as four BF16 pairs: b their bytes, n their nibbles, tab their block's table
__device__ __forceinline__ void c12_decode8(uint2 b, uint32_t n, uint4 tab, uint32_t (&u)[4]) {
    const uint32_t e0 = c12_exp4(tab, n & 0xFFFFu), e1 = c12_exp4(tab, n >> 16);
    u[0] = c12_pair<0>(b.x, e0), u[1] = c12_pair<1>(b.x, e0);
    u[2] = c12_pair<0>(b.y, e1), u[3] = c12_pair<1>(b.y, e1);
}
#endif

}  // namespace m5
