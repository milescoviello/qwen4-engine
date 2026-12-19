#include "mg/deq.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace mg {

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {  // subnormal: normalize
            int ee = -1;
            uint32_t mm = m;
            do {
                ++ee;
                mm <<= 1;
            } while ((mm & 0x400u) == 0);
            f = s | ((uint32_t)(127 - 15 - ee) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

namespace {

uint16_t u16(const uint8_t* p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}

void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void q5k_block(const uint8_t* b, float* y) {
    const float d = half_to_float(u16(b)), dmin = half_to_float(u16(b + 2));
    const uint8_t *sc = b + 4, *qh = b + 16, *ql = b + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        int s, m;
        scale_min_k4(is, sc, s, m);
        const float d1 = d * s, m1 = dmin * m;
        scale_min_k4(is + 1, sc, s, m);
        const float d2 = d * s, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) y[j + l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

void q6k_block(const uint8_t* b, float* y) {
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = half_to_float(u16(b + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l] = d * sc[is] * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

}  // namespace

void deq_row(q4::TensorType t, const uint8_t* data, int K, int64_t r, float* y) {
    const q4::BlockGeom g = q4::block_geom(t);
    if (g.elems == 0 || K % g.elems != 0) throw std::runtime_error("deq_row: unreadable type or K");
    const uint8_t* row = data + r * (K / g.elems) * g.bytes;
    switch (t) {
        case q4::TensorType::F32:
            std::memcpy(y, row, (size_t)K * 4);
            break;
        case q4::TensorType::Q8_0:
            for (int b = 0; b < K / 32; ++b) {
                const uint8_t* p = row + b * 34;
                const float d = half_to_float(u16(p));
                for (int i = 0; i < 32; ++i) y[b * 32 + i] = d * (float)(int8_t)p[2 + i];
            }
            break;
        case q4::TensorType::Q5_K:
            for (int b = 0; b < K / 256; ++b) q5k_block(row + b * 176, y + b * 256);
            break;
        case q4::TensorType::Q6_K:
            for (int b = 0; b < K / 256; ++b) q6k_block(row + b * 210, y + b * 256);
            break;
        default:
            throw std::runtime_error(std::string("deq_row: no reader for ") + q4::type_name(t));
    }
}

}  // namespace mg
