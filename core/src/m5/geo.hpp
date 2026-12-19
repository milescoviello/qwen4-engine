// geo.hpp - Mistral 5 Nano geometry, checked against params.json when a checkpoint opens.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace m5 {
namespace geo {
constexpr int E = 3072, WR = 3, V = 262144, SUB = 72;
constexpr int GH = 24, GK = 128, GV = 64, NHH = 3, CK = 4;
constexpr int GQ = GH * GK, GKD = NHH * GH * GK, GVD = NHH * GH * GV, GO = GH * GV;
constexpr int GCONV = GQ + GKD + GVD;              // channels through the causal conv
constexpr int GPROJ = GCONV + GO + GH * NHH + GH;  // q k v | gate | beta | decay
constexpr int AH = 16, AD = 256, AQ = AH * AD, AKV = 2 * AD;
constexpr int IH = 4, ID = 128, TOPK = 2048;
constexpr int AXR = AQ + AKV + ID + IH;  // attention rows on the mixer input: q k v | index k | weights
constexpr int NE = 512, K = 10, LAT = 768, FE = 4096, SH = 4096, FD = 12288;
constexpr int RX = NE + LAT;  // router logits | latent, both on the pre-mixer residual
constexpr float RSCALE = 3.16f, CLAMP = 16.f, EPS = 1e-5f, IEPS = 1e-6f, MAXF = 0.1f;
// one routed expert as the checkpoint stores it: w1 codes, w1 scales, w2 codes, w2 scales (MXFP4, E8M0 per 32)
constexpr uint64_t W1B = uint64_t(FE) * LAT / 2, S1B = uint64_t(FE) * LAT / 32;
constexpr uint64_t W2B = uint64_t(LAT) * FE / 2, S2B = uint64_t(LAT) * FE / 32;
constexpr uint64_t SLOT = W1B + S1B + W2B + S2B;
// the store holds an expert's down projection by 32-column groups (its readers take only the nonzero hidden columns):
// per group, the LAT row scales, then each column's LAT codes (rows 2c | 2c+1 << 4); the same bytes as w2 codes |
// scales
constexpr int DG = FE / 32;
constexpr uint64_t DOWN = W1B + S1B, DOWNB = W2B + S2B, GROUPB = LAT + 32 * LAT / 2;
static_assert(DG * GROUPB == DOWNB);
}  // namespace geo

enum class Mixer : uint8_t { None, Gdp, Attn };

/// One block of the 72-sublayer pattern: a mixer and the MoE after it, or a dense FFN. `ck` is the checkpoint's layer
/// index for all of its tensors; `gdp`, `attn`, `moe_i`, `dense_i` count the blocks of each kind before it.
struct Block {
    Mixer mixer = Mixer::None;
    bool moe = false, dense = false;
    int ck = 0, gdp = -1, attn = -1, moe_i = -1, dense_i = -1;
};

/// The blocks of a hybrid_layer_pattern ("M" GDP, "*" sparse attention, "E" MoE, "-" dense FFN).
std::vector<Block> blocks_of(const std::string& pattern);

}  // namespace m5
