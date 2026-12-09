// quant.cuh - element decoders for every weight format the Qwen4 IQ4_XS GGUF holds (reference path: one element at a
// time, block scales recomputed per call; correct, not fast). Layouts are the GGUF block formats.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace q4 {

enum DType : int {
    T_F32 = 0,
    T_F16 = 1,
    T_Q5_0 = 6,
    T_Q8_0 = 8,
    T_Q4_K = 12,
    T_Q5_K = 13,
    T_Q6_K = 14,
    T_IQ4_NL = 20,
    T_IQ4_XS = 23,
    T_BF16 = 30
};

__host__ __device__ inline float q4_half(const uint8_t* p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t bits;
    if (e == 0) {
        if (m == 0)
            bits = s << 31;
        else {  // subnormal
            int ee = -1;
            uint32_t mm = m;
            do {
                ++ee;
                mm <<= 1;
            } while ((mm & 0x400) == 0);
            bits = (s << 31) | ((uint32_t)(127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31)
        bits = (s << 31) | 0x7f800000u | (m << 13);
    else
        bits = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

__host__ __device__ inline float q4_bf16(const uint8_t* p) {
    const uint32_t bits = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 24);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

__host__ __device__ inline int8_t q4_iq4nl_value(int i) {
    const int8_t v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return v[i];
}

__host__ __device__ inline void q4_scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Block geometry: elements and bytes per block.
__host__ __device__ inline int q4_block_elems(int t) {
    switch (t) {
        case T_F32:
        case T_F16:
        case T_BF16:
            return 1;
        case T_Q5_0:
        case T_Q8_0:
        case T_IQ4_NL:
            return 32;
        default:
            return 256;
    }
}
__host__ __device__ inline int q4_block_bytes(int t) {
    switch (t) {
        case T_F32:
            return 4;
        case T_F16:
        case T_BF16:
            return 2;
        case T_Q5_0:
            return 22;
        case T_Q8_0:
            return 34;
        case T_IQ4_NL:
            return 18;
        case T_Q4_K:
            return 144;
        case T_Q5_K:
            return 176;
        case T_Q6_K:
            return 210;
        case T_IQ4_XS:
            return 136;
        default:
            return 0;
    }
}

/// Element `i` of a row stored in format `t`.
__host__ __device__ inline float q4_elem(int t, const uint8_t* row, int64_t i) {
    switch (t) {
        case T_F32: {
            float f;
            memcpy(&f, row + 4 * i, 4);
            return f;
        }
        case T_F16:
            return q4_half(row + 2 * i);
        case T_BF16:
            return q4_bf16(row + 2 * i);
        case T_Q8_0: {
            const uint8_t* b = row + (i / 32) * 34;
            return q4_half(b) * (float)(int8_t)b[2 + i % 32];
        }
        case T_Q5_0: {
            const uint8_t* b = row + (i / 32) * 22;
            const float d = q4_half(b);
            uint32_t qh;
            memcpy(&qh, b + 2, 4);
            const int j = (int)(i % 32);
            int v;
            if (j < 16)
                v = ((b[6 + j] & 0x0F) | (((qh >> j) << 4) & 0x10)) - 16;
            else
                v = ((b[6 + j - 16] >> 4) | ((qh >> (j - 16 + 12)) & 0x10)) - 16;
            return d * (float)v;
        }
        case T_IQ4_NL: {
            const uint8_t* b = row + (i / 32) * 18;
            const int j = (int)(i % 32);
            const uint8_t q = b[2 + (j % 16)];
            return q4_half(b) * (float)q4_iq4nl_value(j < 16 ? (q & 0xF) : (q >> 4));
        }
        case T_IQ4_XS: {
            const uint8_t* b = row + (i / 256) * 136;
            const int j = (int)(i % 256), ib = j / 32, jj = j % 32;
            const float d = q4_half(b);
            const uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
            const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const uint8_t q = b[8 + ib * 16 + (jj % 16)];
            return d * (float)(ls - 32) * (float)q4_iq4nl_value(jj < 16 ? (q & 0xF) : (q >> 4));
        }
        case T_Q4_K:
        case T_Q5_K: {
            const bool five = t == T_Q5_K;
            const uint8_t* b = row + (i / 256) * (five ? 176 : 144);
            const float d = q4_half(b), dmin = q4_half(b + 2);
            const uint8_t* sc = b + 4;
            const uint8_t* qh = b + 16;
            const uint8_t* qs = five ? b + 48 : b + 16;
            const int j = (int)(i % 256), c = j / 64, w = j % 64, half = w / 32, l = w % 32, is = 2 * c + half;
            int s, m;
            q4_scale_min_k4(is, sc, s, m);
            const uint8_t ql = qs[32 * c + l];
            int v = half ? (ql >> 4) : (ql & 0xF);
            if (five && (qh[l] & (1u << (2 * c + half)))) v += 16;
            return d * (float)s * (float)v - dmin * (float)m;
        }
        case T_Q6_K: {
            const uint8_t* b = row + (i / 256) * 210;
            const int j = (int)(i % 256), n = j / 128, w = j % 128, quarter = w / 32, l = w % 32;
            const uint8_t* ql = b + 64 * n;
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
            const float d = q4_half(b + 208);
            int q;
            switch (quarter) {
                case 0:
                    q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
                    break;
                case 1:
                    q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
                    break;
                case 2:
                    q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                    break;
                default:
                    q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                    break;
            }
            return d * (float)sc[l / 16 + 2 * quarter] * (float)(q - 32);
        }
        default:
            return 0.0f;
    }
}

}  // namespace q4
