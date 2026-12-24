#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "m5/live.hpp"
#include "mg/draft.hpp"
#include "mg/geo.hpp"
#include "mg/kern.cuh"
#include "mmv.cuh"

namespace mg {

struct Options {
    std::string gguf;
    int ctx = 1048576;
    int64_t vram_free_mib = 1024;
    int max_vram_cells = 0;
    int chunk = 2048;
    int ffn_rows = 512;
    int ring = 4096;
    bool profile = false;
    std::string drafter;
    bool act8 = false;
    std::string dump;
};

struct Stats {
    double t_proj = 0, t_attn = 0, t_ffn = 0, t_other = 0;
};

class Engine {
public:
    explicit Engine(const Options& o);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    int feed(const int32_t* tokens, int n, float* logits = nullptr);
    void verify(const int32_t* tokens, int T, float* logits);
    void accept(int k);
    void feed_top(const int32_t* tokens, int n, float* vals, int32_t* ids);
    void verify_top(const int32_t* tokens, int T, float* vals, int32_t* ids);
    bool drafting() const { return dr_ != nullptr; }
    void draft(int32_t anchor, int32_t* drafts, float* probs);
    void reset();
    void save(int id);
    void restore(int id);
    bool has_checkpoint(int id) const { return snaps_.count(id) > 0; }
    void drop_checkpoint(int id) { snaps_.erase(id); }
    int position() const { return pos_; }
    int max_ctx() const { return o_.ctx; }
    int vram_cells() const { return vram_cells_; }
    const std::vector<int32_t>& history() const { return hist_; }
    const Stats& stats() const { return stats_; }
    uint64_t state_hash();
    void park(const std::vector<int>& ids, const std::vector<int32_t>& pending, const std::string& path);
    struct Unparked {
        int position, which;
        std::vector<int32_t> pending;
    };
    Unparked unpark(const std::string& path, int upto, const std::vector<int>& ids);
    void note_decoded(int n) { generated_ += n, since_prompt_ += n; }

private:
    struct Mat {
        uint8_t* w = nullptr;
        int rows = 0, K = 0;
        q4::TensorType type = q4::TensorType::F32;
    };
    struct Block {
        Mat qkg, v, o, gu, down;
        float *attn_norm, *post_attn, *ffn_norm, *post_ffn, *qn, *kn;
        KvLayer kv;
    };
    struct Snap {
        int pos;
        std::vector<int32_t> hist;
        __half* host = nullptr;
    };

    void load();
    void load_weights();
    Mat upload(const std::vector<std::string>& names, int K);
    float* upload_f32(const std::string& name, int n);
    void* dalloc(uint64_t bytes);
    void alloc_state();
    void alloc_caches();
    void refill_rings();
    void matmul(const Mat& m, const float* x, int T, float* y, bool swiglu = false);
    void stage(const int32_t* tokens, int T);
    void pass(int T);
    void window(int T);
    void block(int l, int T);
    void ffn(const Block& b, int T);
    void head(int row0, int rows, float* host_logits);
    void top_rows(int rows, float* vals, int32_t* ids);
    void live_tick(bool busy, int reading);
    void probe(const float* d, uint64_t n, int l, const char* op);
    double sync_now();
    void cells_to_host(int l, int a, int b, __half* k, __half* v);
    void cells_from_host(int l, int a, int b, const __half* k, const __half* v);

    Options o_;
    std::unique_ptr<q4::GgufFile> g_;
    cudaStream_t st_ = nullptr;
    std::vector<void*> allocs_;
    std::vector<Block> blocks_;
    Mat head_;
    float* out_norm_ = nullptr;
    float rope_base_ = 0, logit_scale_ = 0, softcap_ = 0;
    const uint8_t* embd_ = nullptr;
    uint8_t* embd_pinned_ = nullptr;
    int64_t embd_row_ = 0;

    uint8_t *emb_host_ = nullptr, *emb_dev_ = nullptr;
    float *x_ = nullptr, *h_ = nullptr, *qkg_ = nullptr, *vp_ = nullptr, *ao_ = nullptr, *gu_ = nullptr;
    __half *q16_ = nullptr, *k16_ = nullptr, *v16_ = nullptr;
    float *part_ = nullptr, *logits_ = nullptr, *sums_ = nullptr;
    float* taps_ = nullptr;
    int tap_of_[geo::NL];
    int32_t* ids_ = nullptr;
    int* pos_d_ = nullptr;
    int* pos_h_ = nullptr;
    cudaGraphExec_t graphs_[geo::MAXQT + 1] = {};
    float *top_sv_ = nullptr, *top_v_ = nullptr;
    int32_t *top_si_ = nullptr, *top_i_ = nullptr;
    uint8_t* stage_ = nullptr;
    uint2* frag_ = nullptr;
    uint2* qfrag_ = nullptr;
    float2* qsc_ = nullptr;
    q4::QAct qa_;

    int pos_ = 0, span_ = 0;
    std::vector<int32_t> hist_;
    std::map<int, Snap> snaps_;
    int vram_cells_ = 0;
    std::vector<void*> hosts_;
    std::pair<__half*, __half*> host_[geo::NL] = {};
    Staging older_;
    bool graphless_ = false;
    Stats stats_;

    std::unique_ptr<Drafter> dr_;
    void context_rows(int row0, int n, int pos0);
    std::unique_ptr<m5::Live> live_;
    double t0_ = 0;
    bool live_busy_ = false;
    uint64_t read_ = 0, generated_ = 0, since_prompt_ = 0;
};

}  // namespace mg
