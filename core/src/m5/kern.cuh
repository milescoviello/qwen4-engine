#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "geo.hpp"

namespace m5 {

enum class Fmt : uint8_t { BF16, FP8, Q8, C12, Q4 };

struct Mat {
    Fmt fmt = Fmt::BF16;
    int rows = 0, cols = 0;
    const void* w = nullptr;
    const int8_t* s = nullptr;
    const float* f = nullptr;
};

constexpr int MV_T = 8;

void mv(const Mat& m, const float* x, int xs, float* y, int ys, int T, cudaStream_t st);
void mv_rows(const Mat& m, const int* ids, const int* n, int cap, const float* x, float* y, cudaStream_t st);

void embed(const uint16_t* emb, int T, float* R, cudaStream_t st);
void image_rows(const float* rows, const int* pos, int n, uint16_t* emb, cudaStream_t st);
void drop_rows(float* rows, int n, int skip, int width, cudaStream_t st);
void read_rms(const float* R, const float* l, const float* w, float* out, int T, cudaStream_t st);
void write(float* R, const float* u, const float* wl, const float* rl, int T, cudaStream_t st);
void rms(const float* x, int xs, const float* w, float* y, int ys, int n, int groups, int T, float eps,
         cudaStream_t st);
void layernorm(const float* x, int xs, const float* w, const float* b, float* y, int ys, int n, int T, float eps,
               cudaStream_t st);
void sqrelu(float* x, int xs, int n, int T, cudaStream_t st);
void add(float* y, int ys, const float* a, int as, int n, int T, cudaStream_t st);

void gdp_conv(const float* proj, float* hist, const float* w, float* out, int T, cudaStream_t st,
              float* snap = nullptr);
constexpr int GSC = 12;
void gdp_step(float* conv, const float* proj, const float* a_log, const float* dt_bias, float* S, float* o, float* sc,
              int T, cudaStream_t st, float* snap = nullptr);
void gdp_gate_norm(const float* o, const float* proj, const float* w, float* y, int T, cudaStream_t st);

struct AttnCache {
    uint8_t *k, *v, *ik;
    float *ks, *vs, *iks;
    int cap;
};
// the attention kernels read their first position from device memory, so one captured graph serves every position
void attn_store(const float* ax, const float* kn_w, const float* kn_b, AttnCache c, const int* posp, int pos_max, int T,
                cudaStream_t st);
void index_scores(const float* qi, const float* wi, AttnCache c, const int* posp, int pos_max, int T, float* scores,
                  int sstride, cudaStream_t st);
/// ascending index order, the lowest indices first among equal scores; work starts zeroed
constexpr int TOPK_BINS = 2048, TOPK_BLOCKS = 128, TOPK_MANY = 8;
constexpr uint64_t TOPK_WORK_INTS = uint64_t(TOPK_MANY) * (TOPK_BINS + 4 + 2 * TOPK_BLOCKS);
void topk(const float* scores, int sstride, const int* posp, int T, int* sel, int* work, cudaStream_t st);
constexpr int ATTN_SPLIT_T = 4, ATTN_S = 8;
constexpr uint64_t ATTN_PART_FLOATS = uint64_t(ATTN_SPLIT_T) * geo::AH * ATTN_S * (geo::AD + 2);
void attn(const float* ax, AttnCache c, const int* sel, const int* posp, int T, float* o, float* part, cudaStream_t st);
void set_int(int* p, int v, cudaStream_t st);
void index_query(float* qi, const float* ax, float* wi, int T, cudaStream_t st);

void route(const float* logits, int ls, const float* bias, int* ids, float* wts, int T, cudaStream_t st);
void expert_up(const uint8_t* const* slots, const float* lat, int ls, float* h, int P, cudaStream_t st);
void expert_down(const uint8_t* const* slots, const float* h, float* y, int P, cudaStream_t st);
constexpr int RAM_MAX = 8;
struct RamList {
    int n;
    int pair[RAM_MAX];
    const uint8_t* slot[RAM_MAX];
};
void experts_ram(const uint8_t* const* slots, const int* nmiss, const float* lat, int ls, float* h, float* y, int* cpu,
                 RamList* list, int P, cudaStream_t st);
void moe_sum(const float* y, const int* cpu, const float* ycpu, const float* wts, float* acc, int T, cudaStream_t st);
void card_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, float* wts, int n,
                cudaStream_t st);
void lookup_pairs(const int* ids, const uint8_t* const* table, const uint8_t** slots, int* cpu, int* nmiss, int* ids_h,
                  const float* lat, int ls, float* lat_h, unsigned* bell, const unsigned* seq, int T, cudaStream_t st);
void wait_host(const unsigned* done, const unsigned* seq, const int* nmiss, unsigned long long* waited,
               cudaStream_t st);

void to_fp8(const uint16_t* w, const float* qs, uint8_t* out, int8_t* se, int64_t rows, int cols, cudaStream_t st);
void bf16_to_f32(const uint16_t* x, float* y, int64_t n, cudaStream_t st);
constexpr int Q8_STEPS = 30;
void to_q8(const uint16_t* w, int8_t* q, float* sc, int64_t rows, int cols, cudaStream_t st);
void to_q4(const uint16_t* w, uint8_t* q, float* sc, int64_t rows, int cols, cudaStream_t st);
void argmax(const float* x, int n, int* out, cudaStream_t st);
void top_prob(const float* x, int n, int* out, float* p, cudaStream_t st);
void top_prob_listed(const float* x, const int* n, const int* ids, int* out, float* p, cudaStream_t st);
constexpr int TOP_N = 32, TOP_N_CAND = 64 * TOP_N;
void top_n(const float* x, int rows, float* cand_v, int* cand_i, float* top_v, int* top_i, cudaStream_t st);
void top_n_listed(const float* x, const int* n, const int* ids, float* cand_v, int* cand_i, float* top_v, int* top_i,
                  cudaStream_t st);

constexpr int ROUGH_CAP = 4096;
constexpr int ROUGH_TILE = 16;
struct RoughMat {
    uint32_t* codes = nullptr;
    uint16_t* scales = nullptr;
    int rows = 0;
};
void to_rough(const uint16_t* w, const RoughMat& m, cudaStream_t st);
void rough_scores(const RoughMat& m, const int8_t* x, const float* x_scale, float* y, int ys, int T, cudaStream_t st);
struct RoughHead {
    Mat exact;
    RoughMat rough;
    float margin;
    int8_t* x;
    float *x_scale, *scores, *bound, *y;
    int *ids, *count;
};
void rough_top_n(const RoughHead& h, const float* x, int xs, int T, float* top_v, int* top_i, cudaStream_t st);

}  // namespace m5
