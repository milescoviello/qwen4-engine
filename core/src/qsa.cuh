// QSA: each window token's block selection over the pooled indexer keys, and the window's attention over the union
// of the blocks it selected.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "ops.cuh"

namespace q4 {

namespace qsa {
constexpr int TOP = 512;   // pools a token picks
constexpr int BINS = 512;  // first-round histogram: score bits 30..22
constexpr int RING = 32;   // raw indexer key rows kept (row p at p % RING): a window's 16 and the 3 before it
// NVFP4 K/V, the cache's trained format: per (cell, kv head) AD / 2 code bytes (byte j holds dim 2 j in its low
// nibble, 2 j + 1 in its high; bit 3 the sign, bits 0..2 the E2M1 level), then AD / 16 E4M3 scales, one per 16 dims
constexpr int KVROW = geo::AD / 2 + geo::AD / 16;
}  // namespace qsa

/// The union a window's attention reads: count pools, each with the mask of the window tokens that picked it.
struct QsaUnion {
    int32_t* pools;
    uint32_t* masks;
    int32_t* count;
};

/// Device scratch of the selection for caches of up to max_cells cells; hist, sel, any and done stay zero between
/// windows.
struct QsaScratch {
    int ld = 0;  // pools a row: max_cells / 4 + 1
    float* score = nullptr;
    uint32_t* hist = nullptr;
    uint64_t* cand = nullptr;
    uint32_t* sel = nullptr;
    uint32_t* any = nullptr;
    uint32_t* done = nullptr;
    QsaUnion u{};
};
QsaScratch qsa_alloc(int max_cells);

/// The window's raw indexer keys k ([T][ID]) into the ring, and the pooled key of every group of 4 a window token
/// completes: the mean of its 4 raw keys, RMS-normed (weight w), roped at the group's first position, as E4M3 bytes
/// (pooled[g][ID], round to nearest even, saturating: the indexer's trained format).
void op_pool_keys(const float* k, float* ring, const float* w, const int* pos, int T, uint8_t* pooled, cudaStream_t st);

/// The window's union from its indexer queries iq ([T][IH][ID], normed and roped; scored as their E4M3 values) and the
/// pooled keys: token t at p = pos + t picks, among the complete pools g < (p + 1) / 4, the TOP with the largest
/// sum_h relu(q_h . k_g) / sqrt(ID) (ties to the lower pool; all of them when there are no more than TOP). The union is
/// every pool below (pos + 1) / 4 that some token picked, in order, then the window's own pools (pos + 1) / 4 .. (pos +
/// T) / 4; while no token sees more than TOP pools it is every pool to (pos + T) / 4 and stays implicit (u is not
/// written).
void op_qsa_select(const float* iq, const uint8_t* pooled, const int* pos, int T, QsaScratch& s, cudaStream_t st);

/// A layer's NVFP4 K and V. Cell c is at slot c % ring of k and v (device memory). With hk / hv (device pointers to
/// mapped pinned host memory holding every cell) the ring keeps only the newest cells: a window ending at cell n reads
/// cell c from the ring when c >= n - (ring - MAXQT), else from the host copy (the MAXQT spare slots cover cells a cut
/// verify window wrote past the next window). Without them the ring holds every cell.
struct KvCache {
    uint8_t *k = nullptr, *v = nullptr, *hk = nullptr, *hv = nullptr;
    int ring = 0;
};

/// cache rows [pos, pos + T) of K and V = k, v ([T][AKV][AD]) as NVFP4: FlashInfer's writer with global scale 1 on the
/// bf16-rounded values (an E4M3 scale of amax / 6 per 16 values, E2M1 codes of value / scale, ties to even)
void op_store_kv(const float* k, const float* v, const KvCache& kv, const int* pos, int T, cudaStream_t st);

/// Floats of the partials op_attention needs.
uint64_t attn_part_floats();
/// The window's gated attention over the union: token t at p = pos + t sees cell c of pool g when c <= p and t picked
/// g or g is its own partial pool (p + 1) / 4.
void op_attention(const float* qg, const KvCache& kv, const int* pos, const QsaUnion& u, int T, float* part, float* out,
                  cudaStream_t st);

}  // namespace q4
