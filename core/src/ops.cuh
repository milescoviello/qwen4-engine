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
constexpr int MAXS = 4;    // most sessions a step
}  // namespace geo

/// A step's rows, in device memory so one captured graph serves every split: row r is position rpos[r] of session
/// rslot[r]; session s owns rows r0[s] .. r0[s] + T[s] - 1 from position pos[s] (T[s] 0: not in the step), and a
/// commit advances it over its first n[s].
struct StepRows {
    int rpos[geo::MAXQT], rslot[geo::MAXQT];
    int r0[geo::MAXS], T[geo::MAXS], pos[geo::MAXS], n[geo::MAXS];
    int ahead[geo::MAXS];  // cells already stored past the window (a prompt chunk's later ones), beyond MAXQT
};

/// Row r's position and session, from the sessions' row ranges (as rpos and rslot hold them for up to MAXQT rows)
__device__ __forceinline__ void row_of(const StepRows* R, int r, int& pos, int& slot) {
    pos = 0, slot = 0;
    for (int s = 0; s < geo::MAXS; ++s)
        if (r >= R->r0[s] && r < R->r0[s] + R->T[s]) pos = R->pos[s] + r - R->r0[s], slot = s;
}

void op_embed(const uint8_t* E, int type, uint64_t row_bytes, const int32_t* tokens, int T, float* res,
              cudaStream_t st);
/// y[t][g n + i] = x[t][g n + i] rsqrt(mean_i x^2 + eps) w[g n + i] for `groups` groups of n
void op_rms_group(const float* x, const float* w, float* y, int n, int groups, int T, cudaStream_t st);
/// res[t][s][i] += 2 sigmoid(inj[t][s] / 4) out[t][i], inj rows of `inj_stride`
void op_hc_combine(float* res, const float* out, const float* inj, int inj_stride, int T, cudaStream_t st);
/// How a recurrent op treats its state: Step reads it and writes it after the window; Verify reads it and leaves it
/// (the window may be cut short); Commit advances it over the first n[s] tokens of the last window from the inputs
/// that window left, without outputs. Recurrent ops keep one state per session (the first `slots`), each stepped over
/// its own rows.
enum class Recur { Step, Verify, Commit };
/// Each session's state of a recurrent op (p[s]; a session without rows in a step may have none).
struct SlotPtrs {
    float* p[geo::MAXS] = {};
};
/// depthwise causal conv (kernel 4) + silu over the window; state holds the previous 3 inputs per channel
void op_gdn_conv(const float* qkvz, SlotPtrs state, const float* w, float* out, Recur m, const StepRows* rows,
                 int slots, cudaStream_t st);
/// op_gdn_conv in Step mode over a prompt chunk (each session at most T rows), token-parallel: the same outputs
void op_gdn_conv_chunk(const float* qkvz, SlotPtrs state, const float* w, float* out, const StepRows* rows, int T,
                       int slots, cudaStream_t st);
/// the delta rule, token by token, for every value head; o[t][h][j]
void op_gdn_step(const float* conv, const float* ba, const float* dt, const float* a_neg, SlotPtrs S, float* o, Recur m,
                 const StepRows* rows, int slots, cudaStream_t st);
/// o = rms(o per head) w sigmoid(z)
void op_gdn_norm(float* o, const float* qkvz, const float* w, int T, cudaStream_t st);
/// per-head RMS norm in place: head h of token t at x + t * tok_stride + h * head_stride, n values
void op_rms_heads(float* x, int tok_stride, int head_stride, int n, int heads, const float* w, int T, cudaStream_t st);
/// NeoX rope on the first NROT dims of each head at the row's position
void op_rope(float* x, int tok_stride, int head_stride, int heads, const StepRows* rows, int T, cudaStream_t st);
uint64_t argmax_scratch_floats(int rows);
uint64_t topn_scratch_floats(int rows);
/// vals[r][0..32) and ids[r][0..32): the 32 largest of x[r][0..n), largest first (ties to the lower index)
void op_topn(const float* x, int n, int rows, float* scratch, float* vals, int32_t* ids, cudaStream_t st);
/// out[r] = the index of the largest of x[r][0..n) (ties to the lower index)
void op_argmax(const float* x, int n, int rows, float* scratch, int32_t* out, cudaStream_t st);
/// e[t] = the 16 PLE rows of token t (Q5_0, row_bytes each, as stored in raw) as floats
void op_ple_rows(const uint8_t* raw, uint64_t row_bytes, int type, int T, float* e, cudaStream_t st);
/// PLE gate: per (token, stream) the signed square root of the normed key . normed query / sqrt(2048)
void op_ple_gate(const float* keyn, const float* queryn, float* gate, int T, cudaStream_t st);
void op_ple_gated(const float* gate, const float* value, float* gv, int T, cudaStream_t st);
/// res += gv + silu(dilated conv of gvn) token by token; hist holds the previous 9 normed inputs
void op_ple_conv(const float* gv, const float* gvn, SlotPtrs hist, const uint16_t* w_bf16, float* res, Recur m,
                 const StepRows* rows, int slots, cudaStream_t st);

}  // namespace q4
