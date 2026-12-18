// engine.hpp - Mistral 5 Nano on one GPU: dense weights resident, routed experts in a VRAM cache filled from the
// checkpoint.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gemm.cuh"
#include "geo.hpp"
#include "kern.cuh"
#include "st.hpp"

namespace m5 {

struct Options {
    std::string dir;               // checkpoint directory (params.json, consolidated safetensors)
    int ctx = 32768;               // positions one session holds
    int64_t vram_keep_mib = 2560;  // VRAM left free after the expert cache
    int chunk = 64;                // the most tokens decode-sized steps take (routed experts one token at a time)
    int mix = 512;                 // tokens a mixer chunk takes
    int span = 8192;               // tokens a forward pass takes, layer by layer (a layer's experts read once a span)
    int mv_max = 8;                // up to this many tokens a projection is a matvec, past it a tensor-core matmul
    float jitter = 0;       // diagnostic: added to every residual stream after the embedding (amplitude), 0 for none
    bool bf16_all = false;  // keep the projections that ship FP8 scales in BF16 too
};

struct Stats {
    uint64_t expert_uses = 0, expert_loads = 0;
};

class Engine {
public:
    explicit Engine(const Options& o);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// runs tokens through the model from the current position; returns the greedy next token after the last one and,
    /// if `logits` is given, copies its V logits there
    int feed(const int32_t* tokens, int n, float* logits = nullptr);
    void reset();
    /// checkpoint `id` at the current position (the recurrent state, copied to pinned host memory); restore puts the
    /// session back there. Reading on drops the checkpoints past the position it writes from.
    void save(int id);
    void restore(int id);
    int position() const { return pos_; }
    /// every projection of the model as a matvec and as a tensor-core matmul on the same T tokens: the largest relative
    /// difference, with the matrix it was in
    std::pair<double, std::string> check_proj(int T);
    int expert_slots() const { return nslots_; }
    const Stats& stats() const { return stats_; }

private:
    struct GdpW {
        Mat proj, wo;
        float *conv, *o_norm, *a_log, *dt_bias;
    };
    struct AttnW {
        Mat x8, xb, qb, wo;
        float *qn_w, *qn_b, *kn_w, *kn_b;
    };
    struct MoeW {
        Mat rx, up, sh1, sh2;
        float *bias, *lat_norm, *sc_norm, *sc_read;
        const uint8_t* src[geo::NE][4];
    };
    struct DenseW {
        Mat w1, w2;
    };
    struct BlockW {
        float *mix_norm = nullptr, *mix_read = nullptr, *mix_write = nullptr, *mix_retain = nullptr;
        float *ffn_norm = nullptr, *ffn_read = nullptr, *ffn_write = nullptr, *ffn_retain = nullptr;
    };

    void load();
    Mat upload_bf16(const std::vector<const Tensor*>& parts, int cols);
    Mat upload_fp8(const std::vector<std::pair<const Tensor*, const Tensor*>>& parts, int cols);
    float* upload_f32(const Tensor& t);
    void upload_f32_to(float* d, const Tensor& t);
    void* dalloc(uint64_t bytes);
    void h2d(void* dst, const void* src, uint64_t bytes);
    void alloc_state();
    void proj(const Mat& m, const float* x, int xs, float* y, int ys, int T);
    const uint8_t* slot(int moe_i, int e);
    void mixer_gdp(const Block& b, int T);
    void mixer_attn(const Block& b, int pos, int T);
    void moe(const Block& b, int T);
    void moe_pairs(const Block& b, int T);
    void moe_grouped(const Block& b, int T);
    void dense(const Block& b, int T);
    void forward(const int32_t* tokens, int T);

    Options o_;
    std::unique_ptr<Checkpoint> ck_;
    std::vector<Block> blocks_;
    std::vector<BlockW> bw_;
    std::vector<GdpW> gdp_;
    std::vector<AttnW> attn_;
    std::vector<MoeW> moe_;
    std::vector<DenseW> dense_;
    Mat out_;
    float *final_norm_ = nullptr, *readout_ = nullptr;
    const uint16_t* emb_ = nullptr;
    std::vector<void*> allocs_;
    cudaStream_t st_ = nullptr;

    // per-session state
    float *gdp_S_ = nullptr, *gdp_hist_ = nullptr;
    struct Snap {
        int pos;
        float *S, *hist;
    };
    std::map<int, Snap> snaps_;
    void drop_snap(std::map<int, Snap>::iterator it);
    std::vector<AttnCache> cache_;
    int pos_ = 0;

    // workspaces: a span (layer by layer), a mixer chunk, a decode-sized step
    static constexpr int SCORE_Q = 64;  // index queries scored at a time
    static constexpr int STAGE = 16;    // experts in flight from the checkpoint to the pool
    static constexpr int PMAX = 8192;   // routed (token, expert) pairs one grouped matmul takes
    float *R_, *rx_, *xn_, *u_, *u2_, *sh_, *rl_, *acc_, *accn_, *wts_, *y_;
    float* jit_ = nullptr;
    float *xm_, *um_, *proj_, *conv_, *og_, *ax_, *xq_, *qi_, *wi_, *ao_, *ff_, *scores_, *h_, *logits_;
    int *sel_, *ids_, *next_, *tok_d_, *pair_d_;
    uint16_t *xb_, *latb_, *hb_, *emb_d_, *emb_h_ = nullptr;
    GemmTile* tiles_d_;
    int *ids_h_ = nullptr, *tok_h_ = nullptr, *pair_h_ = nullptr;
    GemmTile* tiles_h_ = nullptr;
    const uint8_t** slots_h_ = nullptr;
    const uint8_t** slots_d_;

    // routed expert cache
    uint8_t* pool_ = nullptr;
    int nslots_ = 0;
    std::vector<int> slot_of_;     // moe_i * NE + e -> slot, -1 when not resident
    std::vector<int> owner_;       // slot -> moe_i * NE + e, -1 when free
    std::vector<uint64_t> stamp_;  // slot -> the last layer step that used it (not evicted within it)
    uint64_t call_ = 0;
    std::list<int> lru_;  // slots, least recently used first
    std::vector<std::list<int>::iterator> lru_pos_;
    uint8_t* stage_ = nullptr;  // pinned ring of experts on their way to the pool
    std::vector<cudaEvent_t> stage_ev_;
    int stage_next_ = 0;
    Stats stats_;
};

}  // namespace m5
