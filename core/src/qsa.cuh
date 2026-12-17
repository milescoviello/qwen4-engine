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

/// The union a session's attention reads: count pools, each with the mask of the window tokens that picked it; and
/// per window row its picks among them in union order (lists[row][TOP + 1], lcount[row] of them).
struct QsaUnion {
    int32_t* pools;
    uint32_t* masks;
    int32_t* count;
    int32_t* lists;
    int32_t* lcount;
};

/// A session's device scratch of the selection for caches of up to max_cells cells; hist, sel, any and done stay zero
/// between windows.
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
/// The bytes of a session's scratch for caches of up to max_cells cells, and the scratch placed at `at` (zeroed, that
/// many bytes, 256-byte aligned).
size_t qsa_scratch_bytes(int max_cells);
QsaScratch qsa_place(int max_cells, uint8_t* at);

/// A layer's NVFP4 K and V for a session. Cell c is at slot c % ring of k and v (device memory). With hk / hv (device
/// pointers to mapped pinned host memory holding every cell) the ring keeps only the newest cells: a window ending at
/// cell n reads cell c from the ring when c >= n - (ring - MAXQT), else from the host copy (the MAXQT spare slots cover
/// cells a cut verify window wrote past the next window). Without them the ring holds every cell.
struct KvCache {
    uint8_t *k = nullptr, *v = nullptr, *hk = nullptr, *hv = nullptr;
    int ring = 0;
};

/// A QSA layer's per-session pieces for a step: the selection scratch (shared by the layers), the pooled keys
/// (pooled[g][ID]), the raw-key ring (RING rows of ID) and the K/V; and the stage (shared by the layers,
/// stage_bytes()), where a step's union pools that only host memory holds are gathered before its attention reads them.
struct QsaSessions {
    QsaScratch sc[geo::MAXS];
    uint8_t* pooled[geo::MAXS] = {};
    float* ring[geo::MAXS] = {};
    KvCache kv[geo::MAXS];
    uint8_t* stage = nullptr;
    // each session's cache of host pools, cpools slots (a power of 2; 0: none) by pool id: the pools' bytes as the
    // stage holds them, the pool each slot holds (-1: none) and a step's claim on each slot (-1 between steps)
    uint8_t* cache[geo::MAXS] = {};
    int32_t* ctag[geo::MAXS] = {};
    int32_t* cwin[geo::MAXS] = {};
    int cpools = 0;
};
/// Bytes of a session's cache of `pools` host pools in one layer (its pools, tags and claims, each 256-aligned).
uint64_t stage_cache_bytes(int pools);
/// Session sl's cached pools forgotten (its cells may change: a reset, a restore, a copy, an unpark).
void stage_cache_clear(const QsaSessions& qs, int sl, cudaStream_t st);
/// The stage's bytes: every pool a step's rows can pick (the K and V of both kv heads, a pool's cells).
uint64_t stage_bytes();

/// Each row's raw indexer key (k [T][ID]) into its session's ring, and the pooled key of every group of 4 a row
/// completes: the mean of its 4 raw keys, RMS-normed (weight w), roped at the group's first position, as E4M3 bytes
/// (round to nearest even, saturating: the indexer's trained format).
void op_pool_keys(const float* k, const float* w, const QsaSessions& qs, const StepRows* rows, int T, cudaStream_t st);

/// Each session's union (in sc[s].u) from its rows' indexer queries iq ([T][IH][ID], normed and roped; scored as their
/// E4M3 values) and its pooled keys. With the session's window at pos, its token t at p = pos + t picks, among the
/// complete pools g < (p + 1) / 4, the TOP with the largest sum_h relu(q_h . k_g) / sqrt(ID) (ties to the lower pool;
/// all of them when there are no more than TOP). The union is every pool below (pos + 1) / 4 that some token picked, in
/// order, then the window's own pools (pos + 1) / 4 .. (pos + T) / 4; while no token sees more than TOP pools it is
/// every pool to (pos + T) / 4 and stays implicit (u is not written).
void op_qsa_select(const float* iq, const QsaSessions& qs, const StepRows* rows, int T, int slots, cudaStream_t st);

/// Each row's K and V (k, v [T][AKV][AD]) into its session's cache at its position, as NVFP4: FlashInfer's writer with
/// global scale 1 on the bf16-rounded values (an E4M3 scale of amax / 6 per 16 values, E2M1 codes of value / scale,
/// ties to even)
void op_store_kv(const float* k, const float* v, const QsaSessions& qs, const StepRows* rows, int T, cudaStream_t st);

/// Floats of the partials op_attention needs.
uint64_t attn_part_floats();
/// Each session's gated attention over its union: its token t at p = pos + t sees cell c of pool g when c <= p and t
/// picked g or g is its own partial pool (p + 1) / 4. Not `exact` (a prompt chunk's full window): each token over its
/// own pools only (deep in a context a window's union is many times a token's), with fp16 queries and probabilities,
/// rounding-level against the exact path.
void op_attention(const float* qg, const QsaSessions& qs, const StepRows* rows, int T, int slots, int tile_rows,
                  float* part, float* out, cudaStream_t st, bool exact = true);

}  // namespace q4
