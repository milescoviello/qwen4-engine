// The int8 chunk matmuls of the 4- and 8-bit formats (mmqk.cuh), and the chunk's activations.
#include <cuda_runtime.h>

#include "int8mm.cuh"
#include "mmq.cuh"
#include "mmqk.cuh"

namespace q4 {
namespace {

struct Iq4 : i8::Iq4Fmt {
    static constexpr bool kMin = false;
};
struct Iq4Nl : i8::Iq4NlFmt {
    static constexpr bool kMin = false;
};
struct Q8 : i8::Q8Fmt {
    static constexpr bool kMin = false;
};

}  // namespace

void quantize_chunk(const float* x, int T, int K, QAct& a, cudaStream_t st) {
    if (T % 16 != 0) throw std::runtime_error("quantize_chunk: whole windows of 16 tokens");
    quantize_act_batch(x, 16, K, a, nullptr, T / 16, (int64_t)16 * K, false, st);
}

void mmq_iq4xs(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st) {
    mmqk::launch_mmq<Iq4, 8>(W, rows, K, a, nullptr, nwin, y, st, "mmq iq4xs");
}
void mmq_iq4nl(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st) {
    mmqk::launch_mmq<Iq4Nl, 8>(W, rows, K, a, nullptr, nwin, y, st, "mmq iq4nl");
}
void mmq_iq4nl_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st) {
    mmqk::launch_mmq<Iq4Nl, 8, false>(W, rows, K, a, nullptr, nwin, y, st, "mmq iq4nl int8");
}
void mmq_q8(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st) {
    mmqk::launch_mmq<Q8, 8>(W, rows, K, a, nullptr, nwin, y, st, "mmq q8");
}
void mmq_q8_int8(const uint8_t* W, int64_t rows, int K, const QAct& a, int nwin, float* y, cudaStream_t st) {
    mmqk::launch_mmq<Q8, 8, false>(W, rows, K, a, nullptr, nwin, y, st, "mmq q8 int8");
}

}  // namespace q4
