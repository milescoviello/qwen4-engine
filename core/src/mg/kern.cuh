#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "mg/geo.hpp"

namespace mg {

/// With a host copy a pass from pos reads the ring only for c >= pos - (ring - MAXQT): a verification cut short wrote
/// up to MAXQT positions past it.
struct KvLayer {
    __half* k = nullptr;
    __half* v = nullptr;
    int ring = 0;
    __half* hk = nullptr;
    __half* hv = nullptr;
    const __half* host_k = nullptr;
    const __half* host_v = nullptr;
};
struct Staging {
    __half *k[2] = {}, *v[2] = {};
    int positions = 0, rows = 0;
    float *part = nullptr, *acc = nullptr;
    cudaStream_t copy = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};
    cudaEvent_t ready = nullptr;  // the copies start after it, once the host copy is written
};

void embed_q8(const uint8_t* raw, int64_t row_bytes, int T, float* x, cudaStream_t st);
void rms_norm(const float* x, const float* w, float* y, int T, int n, float eps, cudaStream_t st);
void post_add(float* x, const float* y, const float* w, int T, int n, float eps, cudaStream_t st);
void qkv_prep(const float* qkg, const float* v, const float* qn, const float* kn, bool rope, float base, const int* pos,
              int T, __half* q, __half* k, __half* vh, cudaStream_t st);
void kv_store(const __half* k, const __half* v, const KvLayer& c, const int* pos, int T, cudaStream_t st);
uint64_t attn_part_floats(int T);
void attention(const __half* q, const __half* k, const __half* v, const KvLayer& c, const int* pos, int T, bool window,
               int splits, float* part, float* out, cudaStream_t st);
void attention_staged(const __half* q, const __half* k, const __half* v, const KvLayer& c, const Staging& sg,
                      const int* posd, int pos, int T, float* out, cudaStream_t st);
int attn_splits(int pos, int T, bool window);
void gate_mul(float* o, const float* qkg, int T, cudaStream_t st);
void prep_h_swiglu(const float* gu, int T, uint2* frag, cudaStream_t st);
void softcap(float* y, int64_t n, float scale, float cap, cudaStream_t st);
void argmax_rows(const float* x, int n, int rows, int32_t* out, cudaStream_t st);
uint64_t topk_scratch(int rows);
void topk32(const float* x, int rows, float* sv, int32_t* si, float* vals, int32_t* ids, cudaStream_t st);

}  // namespace mg
