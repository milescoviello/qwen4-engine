// kern.cuh - Mistral 5 decode kernels. Activations are fp32 [T][...] row-major.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "geo.hpp"

namespace m5 {

enum class Fmt : uint8_t { BF16, FP8, Q8, C12, Q4 };

/// A dense matrix [rows][cols] on the GPU: BF16; FP8 E4M3 codes with a power-of-two scale (its exponent, s) per 32
/// columns of a row; int8 codes with an fp32 scale (f) per 32 columns of a row; or BF16 in 12.5 bits (c12.cuh); or
/// 4-bit codes (two a byte, the even column low, -7..7 stored + 8) with an fp32 scale (f) per 32 columns, only for what
/// does not decide the output (an MTP draft's head).
struct Mat {
    Fmt fmt = Fmt::BF16;
    int rows = 0, cols = 0;
    const void* w = nullptr;
    const int8_t* s = nullptr;
    const float* f = nullptr;
};

constexpr int MV_T = 8;  // tokens one matvec pass multiplies

/// y[t][r] = sum_c W[r][c] x[t][c] for t < T; x rows of xs floats, y rows of ys floats.
void mv(const Mat& m, const float* x, int xs, float* y, int ys, int T, cudaStream_t st);
/// y[r] = row ids[r] of the 4-bit matrix m times x (one token), for r < *n (at most cap): a draft's head over a list
void mv_rows(const Mat& m, const int* ids, const int* n, int cap, const float* x, float* y, cudaStream_t st);

/// R[t][k][:] = row t of `emb` (BF16 [T][E]) for each of the 3 streams
void embed(const uint16_t* emb, int T, float* R, cudaStream_t st);
/// emb[pos[i]] = rows[i] as BF16 (the image tokens' rows in place of their embeddings), n rows of E
void image_rows(const float* rows, const int* pos, int n, uint16_t* emb, cudaStream_t st);
/// rows (n of `width` floats, device) without the first `skip` of them: rows skip.. moved to the front (skip 0: as is)
void drop_rows(float* rows, int n, int skip, int width, cudaStream_t st);
/// out[t] = rms(sum_k sigmoid(l[k]) R[t][k]) * w
void read_rms(const float* R, const float* l, const float* w, float* out, int T, cudaStream_t st);
/// R[t][k] = (1 - 0.1 sigmoid(-retain[k])) R[t][k] + 2 sigmoid(write[k]) u[t]
void write(float* R, const float* u, const float* wl, const float* rl, int T, cudaStream_t st);
/// y[t][g n + i] = x[t][g n + i] rsqrt(mean_i x^2 + eps) w[g n + i]; x rows of xs, y rows of ys
void rms(const float* x, int xs, const float* w, float* y, int ys, int n, int groups, int T, float eps,
         cudaStream_t st);
/// y[t] = layernorm(x[t]) w + b over n values
void layernorm(const float* x, int xs, const float* w, const float* b, float* y, int ys, int n, int T, float eps,
               cudaStream_t st);
/// x = 16 tanh(x / 16), then relu(x)^2, over rows of n values (stride xs)
void sqrelu(float* x, int xs, int n, int T, cudaStream_t st);
/// y[t][i] += a[t][i]
void add(float* y, int ys, const float* a, int as, int n, int T, cudaStream_t st);

/// causal conv (kernel 4) + silu over the q k v channels of each token's projection; hist holds the last 3 inputs; with
/// snap, the history after each token but the last ([T - 1][3][GCONV])
void gdp_conv(const float* proj, float* hist, const float* w, float* out, int T, cudaStream_t st,
              float* snap = nullptr);
/// gated delta product: per value head, decay, then 3 delta-rule updates, then read with q; o[t][1536]; with snap, the
/// state after each token but the last ([T - 1][GH][GK][GV]). conv's q and keys are normalized in place; sc holds
/// [T][GH][GSC] floats.
constexpr int GSC = 12;
void gdp_step(float* conv, const float* proj, const float* a_log, const float* dt_bias, float* S, float* o, float* sc,
              int T, cudaStream_t st, float* snap = nullptr);
/// y = grouped rms(o silu(gate)) w, groups of 64
void gdp_gate_norm(const float* o, const float* proj, const float* w, float* y, int T, cudaStream_t st);

/// A sparse attention layer's cache: E4M3 codes with a power-of-two scale per 128 values.
struct AttnCache {
    uint8_t *k, *v, *ik;
    float *ks, *vs, *iks;
    int cap;
};
// The attention kernels read the position of their first token (pos) from device memory (posp), so a captured graph
// serves every position; pos_max is the largest position a call may be at.
/// stores the keys, values and index keys of tokens pos .. pos+T-1 (index keys layer-normed first)
void attn_store(const float* ax, const float* kn_w, const float* kn_b, AttnCache c, const int* posp, int pos_max, int T,
                cudaStream_t st);
/// index scores of query t against keys 0 .. pos+t: sum_h w[h] relu(q8[h] . k8[j]) ks[j]; qi [T][4][128], wi [T][4]
/// (nothing for a query with no more than TOPK keys)
void index_scores(const float* qi, const float* wi, AttnCache c, const int* posp, int pos_max, int T, float* scores,
                  int sstride, cudaStream_t st);
/// sel[t][:TOPK] = the TOPK highest scores' key indices of query t (ascending index order, the lowest indices first
/// among equal scores), for queries with more than TOPK keys; work: TOPK_WORK_INTS ints, zero before the first call
constexpr int TOPK_BINS = 2048, TOPK_BLOCKS = 128, TOPK_MANY = 8;
constexpr uint64_t TOPK_WORK_INTS = uint64_t(TOPK_MANY) * (TOPK_BINS + 4 + 2 * TOPK_BLOCKS);
void topk(const float* scores, int sstride, const int* posp, int T, int* sel, int* work, cudaStream_t st);
constexpr int ATTN_SPLIT_T = 4, ATTN_S = 8;
constexpr uint64_t ATTN_PART_FLOATS = uint64_t(ATTN_SPLIT_T) * geo::AH * ATTN_S * (geo::AD + 2);
/// o[t][h] = softmax attention of query head h over the selected keys (all keys 0 .. pos+t while that is <= TOPK);
/// decoding's (T <= ATTN_SPLIT_T) splits each head's keys ATTN_S ways, part (ATTN_PART_FLOATS) holding the splits' sums
void attn(const float* ax, AttnCache c, const int* sel, const int* posp, int T, float* o, float* part, cudaStream_t st);
void set_int(int* p, int v, cudaStream_t st);
/// the index query's per-head E4M3 rounding: qi rounded in place, w[t][h] = proj w[t][h] scale_h / sqrt(512)
void index_query(float* qi, const float* ax, float* wi, int T, cudaStream_t st);

/// router: ids[t][k], weights[t][k] of the 10 experts with the highest sigmoid(logit) + bias, weighted
/// 3.16 softmax(logsigmoid(logit)) over them
void route(const float* logits, int ls, const float* bias, int* ids, float* wts, int T, cudaStream_t st);
/// h[p] = sqrelu(W1 of slot[p] . lat[p / 10]); slots point at SLOT-byte expert records
void expert_up(const uint8_t* const* slots, const float* lat, int ls, float* h, int P, cudaStream_t st);
/// y[p] = W2 of slot[p] . h[p], W2 by 32-column groups (geo::GROUPB), only h's nonzero columns read
void expert_down(const uint8_t* const* slots, const float* h, float* y, int P, cudaStream_t st);
/// the pairs a decoding step reads from RAM over the bus (at most RAM_MAX a block), listed on the card
constexpr int RAM_MAX = 8;
struct RamList {
    int n;
    int pair[RAM_MAX];
    const uint8_t* slot[RAM_MAX];
};
/// the pairs whose slots (in pinned host memory) the host filled, read from RAM over the bus: y[p] the expert's output,
/// cpu[p] = -1; nothing when the step has no misses (*nmiss == 0); list: the card's copy of them
void experts_ram(const uint8_t* const* slots, const int* nmiss, const float* lat, int ls, float* h, float* y, int* cpu,
                 RamList* list, int P, cudaStream_t st);
/// acc[t] = sum_k wts[t][k] y[t * 10 + k], a pair p the CPU computed (cpu[p] >= 0, cpu may be null) from ycpu[cpu[p]]
void moe_sum(const float* y, const int* cpu, const float* ycpu, const float* wts, float* acc, int T, cudaStream_t st);
/// pairs routed to experts the card holds only: slot = table[id] (null: the pair is dropped, its weight 0), none on the
/// CPU (n pairs)
void card_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, float* wts, int n,
                cudaStream_t st);
/// a decoding step's T * 10 routed pairs against table (an expert's VRAM slot by id, null where the CPU computes it):
/// slots set, cpu[p] the CPU's row of pair p (its pairs numbered in order, else -1), their count in *nmiss; the ids
/// and the T latents (rows of ls floats) into pinned host memory, then *bell = *seq for the host
void lookup_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, int* nmiss, int* ids_h,
                  const float* lat, int ls, float* lat_h, unsigned* bell, const unsigned* seq, int T, cudaStream_t st);
/// one thread waits until the host sets *done = *seq (pinned host memory), unless *nmiss is 0; adds the ns to *waited
void wait_host(const unsigned* done, const unsigned* seq, const int* nmiss, unsigned long long* waited,
               cudaStream_t st);

/// FP8 E4M3 codes and per-32 exponents of a BF16 matrix with the checkpoint's power-of-two scales [rows][cols/32]
void to_fp8(const uint16_t* w, const float* qs, uint8_t* out, int8_t* se, int64_t rows, int cols, cudaStream_t st);
void bf16_to_f32(const uint16_t* x, float* y, int64_t n, cudaStream_t st);
/// int8 codes and fp32 scales (absmax / 127 per 32 columns of a row) of a BF16 matrix
/// the int8 scale search: (1 - k / 100) max / 127 for k 0..Q8_STEPS, the least squared error kept
constexpr int Q8_STEPS = 30;
void to_q8(const uint16_t* w, int8_t* q, float* sc, int64_t rows, int cols, cudaStream_t st);
/// BF16 rows to 4-bit codes and a scale per 32 (the block's largest magnitude / 7)
void to_q4(const uint16_t* w, uint8_t* q, float* sc, int64_t rows, int cols, cudaStream_t st);
/// index of the largest of n values (the lowest index on ties)
void argmax(const float* x, int n, int* out, cudaStream_t st);
/// argmax, and the probability softmax gives that index (p, device)
void top_prob(const float* x, int n, int* out, float* p, cudaStream_t st);
/// top_prob over x[0 .. *n), the index found mapped through ids
void top_prob_listed(const float* x, const int* n, const int* ids, int* out, float* p, cudaStream_t st);
/// top_v / top_i[row][TOP_N]: each row's largest logits, value descending, the lower index first among equals;
/// cand_v / cand_i: rows * TOP_N_CAND of work
constexpr int TOP_N = 32, TOP_N_CAND = 64 * TOP_N;
void top_n(const float* x, int rows, float* cand_v, int* cand_i, float* top_v, int* top_i, cudaStream_t st);

}  // namespace m5
