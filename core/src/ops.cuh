// The non-matmul ops of the fast path, batched over a window of T tokens ([T][...] row-major everywhere).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace q4 {

namespace geo {
constexpr int NE = 2048, HC = 4, HCD = NE * HC, LR = 256, INJ = LR + HC;
constexpr int KH = 16, VH = 32, HD = 128, QKV = 2 * KH * HD + VH * HD, QKVZ = QKV + VH * HD;
constexpr int AH = 16, AKV = 2, AD = 256, NROT = 64;
constexpr int IH = 4, ID = 128, IGROUP = 4;
constexpr int MAXQT = 16;  // most tokens a window
}  // namespace geo

void op_embed(const uint8_t* E, int type, uint64_t row_bytes, const int32_t* tokens, int T, float* res,
              cudaStream_t st);
/// y[t][g n + i] = x[t][g n + i] rsqrt(mean_i x^2 + eps) w[g n + i] for `groups` groups of n
void op_rms_group(const float* x, const float* w, float* y, int n, int groups, int T, cudaStream_t st);
/// res[t][s][i] += 2 sigmoid(inj[t][s] / 4) out[t][i], inj rows of `inj_stride`
void op_hc_combine(float* res, const float* out, const float* inj, int inj_stride, int T, cudaStream_t st);
/// How a recurrent op treats its state: Step reads it and writes it after the window; Verify reads it and leaves it
/// (the window may be cut short); Commit advances it over the first *n_dev tokens of the last window from the inputs
/// that window left, without outputs.
enum class Recur { Step, Verify, Commit };
/// depthwise causal conv (kernel 4) + silu over the window; state holds the previous 3 inputs per channel
void op_gdn_conv(const float* qkvz, float* state, const float* w, float* out, int T, Recur m, const int* n_dev,
                 cudaStream_t st);
/// the delta rule, token by token, for every value head; o[t][h][j]
void op_gdn_step(const float* conv, const float* ba, const float* dt, const float* a_neg, float* S, float* o, int T,
                 Recur m, const int* n_dev, cudaStream_t st);
/// o = rms(o per head) w sigmoid(z)
void op_gdn_norm(float* o, const float* qkvz, const float* w, int T, cudaStream_t st);
/// per-head RMS norm in place: head h of token t at x + t * tok_stride + h * head_stride, n values
void op_rms_heads(float* x, int tok_stride, int head_stride, int n, int heads, const float* w, int T, cudaStream_t st);
// Position-dependent ops read the window's first position from device memory (*pos), so a captured graph serves
// every step.
/// NeoX rope on the first NROT dims of each head at the token's position
void op_rope(float* x, int tok_stride, int head_stride, int heads, const int* pos, int T, cudaStream_t st);
/// causal attention of the window's tokens over cells 0..pos+t (at most max_cells), times sigmoid(gate)
/// Floats of the chunk partials op_attention needs for max_cells cells.
uint64_t attn_part_floats(int max_cells);
/// The window's gated attention over the cache: token t (at pos + t) sees cells <= pos + t.
void op_attention(const float* qg, const float* Kc, const float* Vc, const int* pos, int max_cells, int T, float* part,
                  float* out, cudaStream_t st);
/// cache rows [pos, pos + T) = src
void op_store_rows(const float* src, float* cache, int width, const int* pos, int T, cudaStream_t st);
uint64_t argmax_scratch_floats(int rows);
/// out[r] = the index of the largest of x[r][0..n) (ties to the lower index)
void op_argmax(const float* x, int n, int rows, float* scratch, int32_t* out, cudaStream_t st);
/// PLE gate: per (token, stream) the signed square root of the normed key . normed query / sqrt(2048)
void op_ple_gate(const float* keyn, const float* queryn, float* gate, int T, cudaStream_t st);
void op_ple_gated(const float* gate, const float* value, float* gv, int T, cudaStream_t st);
/// res += gv + silu(dilated conv of gvn) token by token; hist holds the previous 9 normed inputs
void op_ple_conv(const float* gv, const float* gvn, float* hist, const uint16_t* w_bf16, float* res, int T, Recur m,
                 const int* n_dev, cudaStream_t st);
/// the pooled indexer key of every group of 4 that a window token completes
void op_pool_keys(const float* raw_k, const float* w, const int* pos, int T, float* pooled, cudaStream_t st);

}  // namespace q4
