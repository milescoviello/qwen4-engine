// deq.hpp - GGUF blocks to floats on the CPU (Q8_0, Q5_K, Q6_K, F32), for the reference path and the tests.
#pragma once
#include <cstdint>

#include "gguf.hpp"

namespace mg {

float half_to_float(uint16_t h);
/// row r of a [rows][K] matrix of type t (K a multiple of the block) into y[K]
void deq_row(q4::TensorType t, const uint8_t* data, int K, int64_t r, float* y);

}  // namespace mg
