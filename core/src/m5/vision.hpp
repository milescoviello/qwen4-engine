// vision.hpp - Mistral 5 Nano's vision encoder (the checkpoint's vision_encoder, patch_merger and adapter): a
// preprocessed image to the rows that replace its [IMG] tokens. Nothing of it stays on the card between encodes: each
// layer's weights are uploaded while the layer before computes, into a work buffer the caller lends for the encode.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "st.hpp"

namespace m5 {

class Vision {
public:
    static constexpr int P = 14, MERGE = 2, CELL = P * MERGE, D = 2048, NH = 16, HD = 128, FF = 6144, MAXSIDE = 1540;
    static constexpr int PK = 608;      // a patch's 3 x 14 x 14 values, zero-padded to the matmuls' 32
    static constexpr int CHUNK = 2048;  // tokens a pass of the FFN and queries an attention pass take
    static constexpr int LAYERS = 30;

    explicit Vision(const Checkpoint& c);  // checks every tensor's dtype and shape, uploads nothing

    /// bytes of the work buffer an encode of an h x w image needs (two layers' weights, activations)
    static uint64_t work_bytes(int h, int w);
    /// rows [(h / 28) (w / 28)][3072] (device, rows of 3072) for a preprocessed image (host, 3 x h x w floats, sides
    /// multiples of 28 and at most 1540) through the first `layers` blocks (all of them but in tests)
    void encode(const float* pixels, int h, int w, uint8_t* work, float* out, cudaStream_t st,
                int layers = LAYERS) const;

private:
    const Tensor& t(const std::string& name, const std::vector<int64_t>& shape) const;
    const Checkpoint& c_;
};

}  // namespace m5
