// kern.cuh - Muse Glimmer's own ops ([T][...] row-major): norms, q/k preparation, the windowed and global attention on
// the fp16 tensor cores, the attention gate, SwiGLU into the prompt matmuls' activations, the head's softcap.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "mg/geo.hpp"

namespace mg {

/// A block's attention cache: K and V as fp16 [slot][KVH][HD]; position c at slot c % ring (a windowed block's ring
/// keeps the newest positions; a global block's ring is its whole capacity). With hk / hv (device pointers to mapped
/// pinned host memory, fp16 [position][KVH][HD], every position) the ring keeps only the newest: a pass from pos reads
/// position c from the ring when c >= pos - (ring - MAXQT) (a verification cut short wrote at most MAXQT past it),
/// else from the host copy.
struct KvLayer {
    __half* k = nullptr;
    __half* v = nullptr;
    int ring = 0;
    __half* hk = nullptr;
    __half* hv = nullptr;
    const __half* host_k = nullptr;  // the host copy's own pointers (copies from it)
    const __half* host_v = nullptr;
};
/// What a prompt pass over keys older than a global block's ring borrows: two buffers of `positions` keys and values
/// (fp16 [position][KVH][HD]) the older keys are copied into in turn on `copy` (copied / done: each buffer's events),
/// and a partial and a running result of `rows` (token, head) rows (HD + 2 floats each).
struct Staging {
    __half *k[2] = {}, *v[2] = {};
    int positions = 0, rows = 0;
    float *part = nullptr, *acc = nullptr;
    cudaStream_t copy = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};
    cudaEvent_t ready = nullptr;  // the pass's stream up to the call: the copies start after it (the host copy written)
};

/// x[t] = token t's embedding row (Q8_0 blocks, raw[t] row_bytes apart) RMS-normed without a weight
void embed_q8(const uint8_t* raw, int64_t row_bytes, int T, float* x, cudaStream_t st);
/// y[t] = x[t] rsqrt(mean x[t]^2 + eps) w, rows of n
void rms_norm(const float* x, const float* w, float* y, int T, int n, float eps, cudaStream_t st);
/// x[t] += rms(y[t]) w (eps), rows of n: a post-norm and the residual add
void post_add(float* x, const float* y, const float* w, int T, int n, float eps, cudaStream_t st);
/// From the fused projection rows (qkg [T][QKG]: q | k | gate) and v ([T][KVD]): q and k RMS-normed per head (weights
/// qn, kn), roped at positions *pos + t (pos in device memory) when `rope` (adjacent pairs, theta_i = base^(-2i / HD)),
/// as fp16 q [T][QH][HD], k [T][KVH][HD], and v as fp16 [T][KVH][HD]
void qkv_prep(const float* qkg, const float* v, const float* qn, const float* kn, bool rope, float base, const int* pos,
              int T, __half* q, __half* k, __half* vh, cudaStream_t st);
/// The window's K and V (fp16 [T][KVH][HD], positions pos ..) into the cache (the newest `ring` of them into the ring,
/// all of them into the host copy)
void kv_store(const __half* k, const __half* v, const KvLayer& c, const int* pos, int T, cudaStream_t st);
/// Floats of attention's partials for T tokens.
uint64_t attn_part_floats(int T);
/// out[t][h * HD ..] = softmax(q_h . k_c / sqrt(HD)) . v_c over the keys position pos + t sees: c <= pos + t and, when
/// `window`, c > pos + t - WIN. Keys from pos on are the window's own (k, v), the earlier ones the cache's (not yet
/// holding the window's). pos: device memory (the kernels read it, so a captured pass serves every position); the keys
/// split `splits` ways (attn_splits for a pass whose position the host knows; splits * T at most 512); part:
/// attn_part_floats(T) of scratch.
void attention(const __half* q, const __half* k, const __half* v, const KvLayer& c, const int* pos, int T, bool window,
               int splits, float* part, float* out, cudaStream_t st);
/// attention for a pass (pos known on the host: a prompt pass, or a decoding window run outside the captured graphs) of
/// a global block whose ring no longer holds every key: the keys older than the ring keeps copied from the host copy
/// into the staging buffers a piece at a time (each key over the bus once a pass, not once a block of rows) and
/// attended piece by piece, then the ring's; the same result as attention()
void attention_staged(const __half* q, const __half* k, const __half* v, const KvLayer& c, const Staging& sg,
                      const int* posd, int pos, int T, float* out, cudaStream_t st);
/// how many ways a pass of T tokens from pos splits its keys
int attn_splits(int pos, int T, bool window);
/// o[t][i] *= sigmoid(gate_t[i]), the gate in qkg's last QD columns
void gate_mul(float* o, const float* qkg, int T, cudaStream_t st);
/// silu(gate) * up of each row of gu ([T][2 FF]: gate | up) as the fp16 activations of the prompt matmuls (prep_h's
/// layout, zeros past T)
void prep_h_swiglu(const float* gu, int T, uint2* frag, cudaStream_t st);
/// y = cap tanh(y scale / cap)
void softcap(float* y, int64_t n, float scale, float cap, cudaStream_t st);
/// out[r] = the index of the largest of x[r][0..n) (ties to the lower index)
void argmax_rows(const float* x, int n, int rows, int32_t* out, cudaStream_t st);
/// Floats (and as many ints) of scratch topk32 needs for `rows` rows.
uint64_t topk_scratch(int rows);
/// The 32 largest logits of each of `rows` rows of V (ties to the lower index), largest first: vals[r][32], ids[r][32]
void topk32(const float* x, int rows, float* sv, int32_t* si, float* vals, int32_t* ids, cudaStream_t st);

}  // namespace mg
