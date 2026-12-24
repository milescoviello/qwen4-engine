// gemm.cuh - tensor-core matmuls for prompt reading (see gemm.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace m5 {

enum class WFmt : uint8_t { BF16, FP8, MXFP4, MXFP4G, Q8, C12 };
enum class Epi : uint8_t { F32, SqReluBF16, F32Rows, SqReluU8 };

/// A weight matrix [rows][cols]: BF16; FP8 E4M3 codes with the exponent of a power-of-two scale per 32 (s); int8 codes
/// with an fp32 scale per 32 (f), applied to each 32-column tile's sums; an expert record's MXFP4 codes [rows][cols/2]
/// followed by its E8M0 scales [rows][cols/32]; an expert's down projection by 32-column groups (MXFP4G, geo::GROUPB:
/// per group the row scales, then each column's codes, rows 2c | 2c + 1 << 4); or BF16 in 12.5 bits (c12.cuh).
struct GemmW {
    WFmt fmt;
    int rows, cols;
    const void* w;
    const int8_t* s;
    const float* f = nullptr;  // Q8: the fp32 scale per 32 columns of a row
    int planes = 2;            // activation planes multiplied: 2 the exact split (rounding and rest), 1 the rounding
};

/// One block column of a grouped matmul: an expert's record and the tokens [tok0, end) of the order it multiplies
/// (each tile at most 64 of them).
struct GemmTile {
    const void* w;
    int tok0, end;
};

/// A grouped matmul's batch of tiles: its pairs from base on (at most max_rows of them), its tiles from tile0.
struct GemmBatch {
    int base, tile0, ntiles;
};

/// The pairs sorted by expert (expert e's from start[e] to start[e + 1], w[e] its weights, null when none is routed to
/// it) cut into tiles of up to 64 pairs and the tiles into batches of at most max_rows pairs: an expert with more pairs
/// than that spans batches. Returns the number of tiles written to tiles.
inline int plan_batches(const int* start, int ne, const void* const* w, int max_rows, GemmTile* tiles,
                        std::vector<GemmBatch>& batches) {
    batches.clear();
    int nt = 0;
    for (int e = 0; e < ne; ++e) {
        if (start[e + 1] == start[e]) continue;
        for (int t0 = start[e]; t0 < start[e + 1]; t0 += 64) {
            const int t1 = t0 + 64 < start[e + 1] ? t0 + 64 : start[e + 1];
            if (batches.empty() || t1 - batches.back().base > max_rows) batches.push_back({t0, nt, 0});
            GemmBatch& bt = batches.back();
            tiles[nt++] = {w[e], t0 - bt.base, t1 - bt.base};
            ++bt.ntiles;
        }
    }
    return nt;
}

/// Activations as two BF16 planes, each [T][cols]: the rounding of each value, then the rest (split_bf16).
/// Y[t][r] = sum_c W[r][c] X[t][c] for t < T (X split rows of xs, Y fp32 rows of ys)
void gemm(const GemmW& w, const uint16_t* X, int xs, int T, float* Y, int ys, cudaStream_t st);
/// H[i] = sqrelu(W1 . lat[token_of[i]]) for each tile's order positions i (W1 of its expert): lat split [T][768], H
/// split rows of 4096 with planes hplane apart
void gemm_experts_up(const uint16_t* lat, int T, const int* token_of, const GemmTile* tiles, int ntiles, uint16_t* H,
                     uint64_t hplane, cudaStream_t st, int planes = 2);
/// Y[pair_of[i]] = W2 . H[i] (fp32 rows of 768), for each tile's order positions i (W2 of its expert)
void gemm_experts_down(const uint16_t* H, uint64_t hplane, const int* pair_of, const GemmTile* tiles, int ntiles,
                       float* Y, cudaStream_t st, int planes = 2);
/// T rows of `cols` floats (rows of xs) split into two contiguous BF16 planes
void split_bf16(const float* x, int xs, uint16_t* y, int cols, int T, cudaStream_t st);

// The int8 tensor-core path (8-bit activations): each activation int8 with a scale per 32 of its row; int8 weights
// (Q8) and the experts' MXFP4 codes (twice an E2M1 value is an integer of int8, exactly) multiplied as they are, each
// 32-column block's int32 sums scaled by the weight row's and the token's scales.
/// T rows of `cols` floats (rows of xs) as int8 [T][cols] (round to nearest of value / s, s = amax / 127 a 32) and
/// their scales [T][cols / 32]
void quant8(const float* x, int xs, int8_t* y, float* s, int cols, int T, cudaStream_t st);
/// Y[t][r] = sum_c W[r][c] X[t][c] for t < T, W int8 (Q8), X from quant8 ([T][cols] and its scales)
void gemm8(const GemmW& w, const int8_t* X, const float* XS, int T, float* Y, int ys, cudaStream_t st);
/// gemm8 by the one-stage kernel (the experts' tiles use it): the pipelined kernel's reference in tests and benchmarks
void gemm8_simple(const GemmW& w, const int8_t* X, const float* XS, int T, float* Y, int ys, cudaStream_t st);
/// gemm_experts_up on int8 latents (quant8 of [T][768]): H[i] = sqrelu(W1 . lat[token_of[i]]) as uint8 [i][4096] with
/// a scale per 32 (HS [i][128], s = amax / 255)
void gemm8_experts_up(const int8_t* lat, const float* lats, const int* token_of, const GemmTile* tiles, int ntiles,
                      uint8_t* H, float* HS, cudaStream_t st);
/// gemm_experts_down on gemm8_experts_up's H: Y[pair_of[i]] = W2 . H[i]
void gemm8_experts_down(const uint8_t* H, const float* HS, const int* pair_of, const GemmTile* tiles, int ntiles,
                        float* Y, cudaStream_t st);

}  // namespace m5
