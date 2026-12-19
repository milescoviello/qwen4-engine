// engine.hpp - Muse Glimmer 1.5 30B (dense) on one GPU from its GGUF: every weight resident in its shipped format
// (Q5_K / Q6_K blocks, the Q8_0 head; the Q8_0 embedding read from the file a row at a time), one session whose
// global blocks cache every position and windowed blocks a ring of the newest.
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
    int ctx = 1048576;             // positions the session holds (the model's window; past VRAM, in pinned RAM)
    int64_t vram_free_mib = 1024;  // VRAM left free after the global blocks' caches
    int max_vram_cells = 0;        // diagnostic: at most this many positions of the global caches in VRAM (0: no cap)
    int chunk = 2048;              // tokens a prompt pass takes
    int ffn_rows = 512;            // a prompt pass's FFN takes its tokens this many at a time
    int ring = 4096;               // positions a windowed block's cache keeps (at least WIN + MAXQT)
    bool profile = false;  // diagnostic: each prompt pass's time by kind of op (the stream synchronized around each)
    std::string drafter;   // the DFlash2 pack (train/df2_pack.py), or "" for none
    bool act8 = false;     // prompt matmuls on the int8 tensor cores, each activation as int8 a scale per 32 (mmq.cuh)
    std::string dump;  // diagnostic: each block's output rows to DIR/blk<l>.f32 (appended a pass at a time), and the
                       // first op of a block that leaves a NaN or Inf named on stderr
};

struct Stats {
    double t_proj = 0, t_attn = 0, t_ffn = 0, t_other = 0;  // with o.profile (s)
};

class Engine {
public:
    explicit Engine(const Options& o);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// reads tokens from the position; returns the greedy next token after the last one and, if `logits` is given,
    /// copies its V logits there
    int feed(const int32_t* tokens, int n, float* logits = nullptr);
    /// a verification: tokens [pending, drafts...] (1 to MAXQT) read in one pass, each one's next-token logits to
    /// logits (host, T rows of V); then accept(k): the first k of them stay read (the rest as if never read)
    void verify(const int32_t* tokens, int T, float* logits);
    void accept(int k);
    /// feed and verify with each row's 32 largest logits instead of all of them (vals / ids [rows][32], largest
    /// first): what the sampler reads, picked on the GPU
    void feed_top(const int32_t* tokens, int n, float* vals, int32_t* ids);
    void verify_top(const int32_t* tokens, int T, float* vals, int32_t* ids);
    /// with a drafter: the tokens after `anchor` (the pending token, at the position) it proposes, Drafter::kDrafts
    /// of them with how sure it is of each
    bool drafting() const { return dr_ != nullptr; }
    void draft(int32_t anchor, int32_t* drafts, float* probs);
    void reset();
    /// checkpoint `id` at the position (the windowed blocks' newest WIN positions copied to pinned host memory; the
    /// global blocks' cells stay where they are); restore puts the session back there
    void save(int id);
    void restore(int id);
    bool has_checkpoint(int id) const { return snaps_.count(id) > 0; }
    void drop_checkpoint(int id) { snaps_.erase(id); }
    int position() const { return pos_; }
    int max_ctx() const { return o_.ctx; }
    /// the newest positions the global blocks keep in VRAM (all of them when it is the window)
    int vram_cells() const { return vram_cells_; }
    const std::vector<int32_t>& history() const { return hist_; }
    const Stats& stats() const { return stats_; }
    /// the cells of every block to the position, and the tokens: for tests
    uint64_t state_hash();
    /// checkpoints ids (with the token each one's session would read next, `pending`) to the file at path (park.cpp)
    void park(const std::vector<int>& ids, const std::vector<int32_t>& pending, const std::string& path);
    struct Unparked {
        int position, which;           // where the session is now: the file's checkpoint `which`
        std::vector<int32_t> pending;  // each of the file's checkpoints' next token
    };
    /// the session as at the file's furthest checkpoint to position upto (its own checkpoints dropped); the file's
    /// checkpoints to there become the session's again as ids[i] (ids empty: none; -1: leave one out)
    Unparked unpark(const std::string& path, int upto, const std::vector<int>& ids);
    /// the live document: the tokens read and decoded since load, and whether a prompt is being read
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
        __half* host = nullptr;  // windowed blocks' K and V of positions pos - n .. pos - 1, n = min(pos, WIN)
    };

    void load();
    void load_weights();
    Mat upload(const std::vector<std::string>& names, int K);
    float* upload_f32(const std::string& name, int n);
    void* dalloc(uint64_t bytes);
    void alloc_state();
    void alloc_caches();
    void refill_rings();  // the global rings' newest positions from the host copy, after a restore
    void matmul(const Mat& m, const float* x, int T, float* y, bool swiglu = false);
    void stage(const int32_t* tokens, int T);  // the tokens' embedding rows and the position, in pinned memory
    void pass(int T);                          // the staged tokens through the blocks
    void window(int T);  // a decoding window (T <= MAXQT): the pass, the head, each row's top 32, as a graph
    void block(int l, int T);
    void ffn(const Block& b, int T);
    void head(int row0, int rows, float* host_logits);
    void top_rows(int rows, float* vals, int32_t* ids);  // the head's rows' 32 largest to host
    void live_tick(bool busy, int reading);
    void probe(const float* d, uint64_t n, int l, const char* op);  // with o_.dump
    double sync_now();
    // positions [a, b) of block l's cache (K then V, fp16 [n][KVD] each) to and from host memory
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
    const uint8_t* embd_ = nullptr;  // the Q8_0 embedding rows, in pinned host memory (the drafter reads them mapped)
    uint8_t* embd_pinned_ = nullptr;
    int64_t embd_row_ = 0;

    // workspaces
    uint8_t *emb_host_ = nullptr, *emb_dev_ = nullptr;
    float *x_ = nullptr, *h_ = nullptr, *qkg_ = nullptr, *vp_ = nullptr, *ao_ = nullptr, *gu_ = nullptr;
    __half *q16_ = nullptr, *k16_ = nullptr, *v16_ = nullptr;
    float *part_ = nullptr, *logits_ = nullptr, *sums_ = nullptr;
    float* taps_ = nullptr;  // with a drafter: each row's residual after the tap blocks, [row][tap][NE]
    int tap_of_[geo::NL];    // the tap a block's output is (-1: none)
    int32_t* ids_ = nullptr;
    int* pos_d_ = nullptr;  // the position the kernels read (staged through pos_h_, pinned)
    int* pos_h_ = nullptr;
    cudaGraphExec_t graphs_[geo::MAXQT + 1] = {};
    float *top_sv_ = nullptr, *top_v_ = nullptr;  // topk32's scratch and its rows
    int32_t *top_si_ = nullptr, *top_i_ = nullptr;
    uint8_t* stage_ = nullptr;  // while loading: a matrix's raw rows
    uint2* frag_ = nullptr;
    uint2* qfrag_ = nullptr;  // act8: the int8 prompt activations and their scales
    float2* qsc_ = nullptr;
    q4::QAct qa_;

    int pos_ = 0, span_ = 0;
    std::vector<int32_t> hist_;
    std::map<int, Snap> snaps_;
    int vram_cells_ = 0;
    std::vector<void*> hosts_;                        // pinned host copies of the global blocks' caches
    std::pair<__half*, __half*> host_[geo::NL] = {};  // block l's host copy (host addresses), K and V
    Staging older_;           // with a host copy: what a pass over keys older than the ring borrows
    bool graphless_ = false;  // this decoding window runs its kernels one by one (past the VRAM rings)
    Stats stats_;

    std::unique_ptr<Drafter> dr_;
    void context_rows(int row0, int n, int pos0);  // rows of taps_ into the drafter's rings, 16 at a time
    std::unique_ptr<m5::Live> live_;
    double t0_ = 0;
    bool live_busy_ = false;
    uint64_t read_ = 0, generated_ = 0, since_prompt_ = 0;
};

}  // namespace mg
