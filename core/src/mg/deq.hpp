#pragma once
#include <cstdint>

#include "gguf.hpp"

namespace mg {

float half_to_float(uint16_t h);
void deq_row(q4::TensorType t, const uint8_t* data, int K, int64_t r, float* y);

}  // namespace mg
