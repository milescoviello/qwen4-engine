// engine.hpp - Mistral 5 Nano on one GPU: dense weights resident, routed experts in a VRAM cache filled from the
// checkpoint.
#pragma once
#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cpuexp.hpp"
#include "gemm.cuh"
#include "geo.hpp"
#include "kern.cuh"
#include "live.hpp"
#include "st.hpp"
#include "store.hpp"
#include "vision.hpp"
#include "vmem.hpp"

namespace m5 {

struct Options {
    std::string dir;               // checkpoint directory (params.json, consolidated safetensors)
    int ctx = 32768;               // positions one session holds
    int kv_step = 65536;           // the attention caches grow (and shrink) by this many positions
    double kv_idle_s = 300;        // idle this long, the caches give back the blocks the session does not use
    int watch_ms = 1000;           // the idle watcher's period
    int64_t vram_keep_mib = 2560;  // VRAM left free after the expert cache
    int64_t ram_keep_mib = 4096;   // system RAM left available after the pinned expert cache
    std::string mtp_file;          // tensors in place of the checkpoint's MTP block's (train/m5mtp.py), or ""
    // one graph: a draft's head reads only the rows of the first draft_vocab_n tokens of this file (int32 ids, the
    // model's most frequent picks first, train/m5vocab.py) and of the tokens the conversation holds; "" for all rows
    std::string draft_vocab;
    int draft_vocab_n = 16384;
    std::string hits;     // file of how often each expert is routed to (read at start, written back), or ""
    std::string experts;  // the expert file (m5repack) the routed experts are read from, or "": the checkpoint
    int chunk = 64;       // the most tokens decode-sized steps take (routed experts one token at a time)
    int mix = 512;        // tokens a mixer chunk takes
    int span = 8192;      // tokens a forward pass takes, layer by layer (a layer's experts read once a span)
    bool act8 = false;    // a prompt's matmuls take each activation's BF16 rounding alone (8 bits), not the exact split
    bool int8 = false;    // with act8: the int8 and MXFP4 prompt matmuls on the int8 tensor cores (activations int8, a
                          // scale per 32)
    int heat_half_life = 1024;  // decoded tokens over which an expert's session heat halves
    double heat_margin = 1.15;  // the heat over the VRAM slot's expert a promotion needs
    bool draft_card = false;    // drafts use only the MTP experts the card holds: no host round trip mid-draft
    bool ram_copies = false;    // RAM copies of experts in VRAM kept (false: they give way first when RAM needs a slot)
    int cpu_threads = 12;       // the threads that compute the routed experts not in VRAM
    int mv_max = 8;             // up to this many tokens a projection is a matvec, past it a tensor-core matmul
    float jitter = 0;        // diagnostic: added to every residual stream after the embedding (amplitude), 0 for none
    bool bf16_all = false;   // keep the projections that ship FP8 scales in BF16 too
    bool graphs = true;      // single-token steps in captured CUDA graphs
    int prompt_ram = 0;      // the RAM slots a prompt's reads may hold at a time (Store::set_cold_cap), 0 for no limit
    int small_prompt = 0;    // a prompt of up to this many tokens is read in decode-sized steps (the bank stays lent)
    bool one_graph = false;  // a decoding step in one graph: the host answers each MoE block through pinned memory
    // one graph: the GPU takes a block's single-token misses held in RAM, read in place over the bus, while their
    // estimated time (an expert at gpu_ram percent of a CPU job's) stays under the CPU's for the rest; 0 for none
    int gpu_ram = 0;
    bool profile = false;  // diagnostic: time each kind of block (the stream synchronized around each)
    // BF16 projections as int8 with a scale per 32 (the scale with the least squared error), bits: 1 GDP q k v gate,
    // 2 GDP out, 4 the output head, 8 / 16 / 32 / 64 the GDP q / k / v / gate alone
    int q8 = 0;
    bool c12 = true;  // the other BF16 projections in 12.5 bits a weight, decoded exactly (c12.cuh)
    bool mtp = true;  // load the MTP block (drafting); its routed experts are the store's last layer
};

struct Stats {
    uint64_t expert_uses = 0, cpu_experts = 0, gpu_ram_experts = 0;  // the misses: all, those the GPU read in RAM
    uint64_t cpu_cols = 0, cpu_cols_read = 0;  // the CPU experts' hidden columns, and those nonzero (read in down)
    double t_route = 0, t_ram = 0, t_cpu = 0;  // decode steps: waiting for routing, for RAM reads, CPU experts (s)
    double t_bank = 0;                         // prompt spans: waiting for the experts a layer streams (s)
    double t_gdp = 0, t_attn = 0, t_moe = 0, t_dense = 0;  // with o.profile: each kind of block, synchronized (s)
    double g_pre = 0, g_post = 0,
           g_gap = 0;   // with o.profile, decoding graphs: GPU time before / after routing, between
    double g_wait = 0;  // one-graph steps: the GPU waiting for the host's CPU experts (s)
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
    /// encodes an image (3 x h x w preprocessed floats on the host, sides multiples of 28 up to 1540) for the image
    /// tokens a later feed reads (negative ids: one row each, in order), keeping its rows from `skip` on (the tokens
    /// before them were read); returns the rows kept. The encoder's work buffer takes VRAM from the resident experts
    /// only for the encode (they are put back after).
    int encode_image(const float* pixels, int h, int w, int skip);
    /// forgets the encoded rows no feed has read (a restore, reset or unpark starts the next prompt's images afresh)
    void drop_images();
    /// whether the checkpoint has the vision encoder
    bool has_vision() const;
    /// checkpoint `id` at the current position (the recurrent state, copied to pinned host memory); restore puts the
    /// session back there. Reading on drops the checkpoints past the position it writes from.
    void save(int id);
    void restore(int id);
    int position() const { return pos_; }
    /// checkpoints ids (with the token each one's session would read next, `pending`) to the file at path: the tokens
    /// to the furthest, each one's recurrent state, the attention cells to there (park.cpp)
    void park(const std::vector<int>& ids, const std::vector<int32_t>& pending, const std::string& path);
    struct Unparked {
        int position, which;           // where the session is now: the file's checkpoint `which`
        std::vector<int32_t> pending;  // each of the file's checkpoints' next token
    };
    /// the session as at the file's furthest checkpoint to position upto (its own checkpoints dropped); the file's
    /// checkpoints to there become the session's again as ids[i] (ids empty: none; -1: leave one out)
    Unparked unpark(const std::string& path, int upto, const std::vector<int>& ids);
    bool has_checkpoint(int id) const { return snaps_.count(id) > 0; }
    /// the tokens the session has read, to its position
    const std::vector<int32_t>& history() const { return hist_; }
    /// a hash of the session's state (recurrent states, attention cells, the MTP block's too, and tokens to its
    /// position), for tests
    uint64_t state_hash();
    /// the MTP block on a prompt (n <= span): how often its first draft at each position from `from` is the token that
    /// follows (mtp.cu)
    double mtp_agreement(const int32_t* tokens, int n, int from);
    /// after a feed of T tokens with drafting on (every token's hidden kept): their final hidden rows ([T][E] fp32,
    /// host) and the head's greedy pick after each (the MTP block's training data: its draft at position t should be
    /// the model's own pick at t + 1)
    void last_rows(int T, float* hidden, int32_t* picks);
    /// on: a prompt's span workspaces stay mapped after it (what last_rows reads), their VRAM kept from the experts
    void hold_span(bool on) { span_hold_ = on; }
    /// drafting with the MTP block (mtp.cu): its cells kept up from now on (call before a conversation is read)
    void set_drafting(bool on) { drafting_ = on && o_.mtp; }
    bool drafting() const { return drafting_; }
    static constexpr int VMAX = 4;  // tokens a verification reads: the pending one and up to 3 drafts
    static constexpr int MAX_IMAGE_ROWS = 8 * 55 * 55;  // a prompt's image rows not read yet (8 images of 1540 px)
    /// a draft: the MTP block's most likely token after `tok` (step 0: tok is the pending token, at the position the
    /// session is at; step i: tok is draft i - 1)
    int draft(int32_t tok, int step, float* p = nullptr);  // p: the draft's probability under the drafter
    /// a verification: tokens [pending, drafts...] (2 to VMAX) read in one pass; each one's next-token logits to
    /// logits (host, T rows of V); then accept(k): the first k of them stay read (the rest as if never read)
    void verify(const int32_t* tokens, int T, float* logits);
    /// the same, each row's TOP_N largest logits instead (top_v, top_i: T rows of TOP_N, value descending, the lower
    /// index first among equals)
    void verify_top(const int32_t* tokens, int T, float* top_v, int32_t* top_i);
    void accept(int k);
    /// every projection of the model as a matvec and as a tensor-core matmul on the same T tokens: the largest relative
    /// difference, with the matrix it was in
    std::pair<double, std::string> check_proj(int T);
    int expert_slots() const { return store_->resident_slots(); }
    int ram_slots() const { return store_->ram_slots(); }
    const StoreStats& store_stats() const { return store_->stats(); }
    /// experts resident in VRAM (fewer while the attention caches hold more positions)
    int resident_experts() const { return store_->resident_slots(); }
    const Stats& stats() {
        if (waited_h_) stats_.g_wait = waited_h_[0] * 1e-9;
        return stats_;
    }
    /// tokens routed to each expert since load, [moe layer][512]
    const std::vector<uint32_t>& expert_uses() const { return uses_; }
    /// where each expert is now (Store::tiers), up to cap of them into out; how many there are
    int expert_tiers(uint8_t* out, int cap) const { return store_->tiers(out, cap); }

private:
    struct GdpW {
        // q k v gate as runs of adjacent parts in one format, each with its first row; beta decay (BF16: they set how
        // fast the state decays); out
        std::vector<std::pair<Mat, int>> proj;
        Mat pbd, wo;
        float *conv, *o_norm, *a_log, *dt_bias;
    };
    struct AttnW {
        Mat x8, xb, qb, wo;
        float *qn_w, *qn_b, *kn_w, *kn_b;
    };
    struct MoeW {
        Mat rx, up, sh1, sh2;
        float *bias, *lat_norm, *sc_norm, *sc_read;
    };
    struct DenseW {
        Mat w1, w2;
    };
    struct MtpW {
        Mat lin;  // [embedding, hidden] (each normalized) to the block's residual
        float *norm_e, *norm_h, *norm, *attn_norm, *ffn_norm;
        AttnW a;
        MoeW m;
    };
    struct BlockW {
        float *mix_norm = nullptr, *mix_read = nullptr, *mix_write = nullptr, *mix_retain = nullptr;
        float *ffn_norm = nullptr, *ffn_read = nullptr, *ffn_write = nullptr, *ffn_retain = nullptr;
    };

    void load();
    Mat upload_bf16(const std::vector<const Tensor*>& parts, int cols);
    Mat upload_q8(const std::vector<const Tensor*>& parts, int cols, int bit);  // BF16 parts, int8 when o_.q8 & bit
    Mat to_int8(const std::vector<const Tensor*>& parts, int cols);             // BF16 parts as int8
    Mat upload_q4(const Tensor& t, int cols);  // a BF16 matrix in 4 bits (what does not decide the output)
    Mat upload_fp8(const std::vector<std::pair<const Tensor*, const Tensor*>>& parts, int cols);
    float* upload_f32(const Tensor& t);
    void upload_f32_to(float* d, const Tensor& t);
    void* dalloc(uint64_t bytes);
    void h2d(void* dst, const void* src, uint64_t bytes);
    void alloc_state();
    void proj(const Mat& m, const float* x, int xs, float* y, int ys, int T);
    int planes() const { return o_.act8 ? 1 : 2; }  // activation planes a prompt's matmuls multiply
    double sync_now();
    void mixer_gdp(const Block& b, int T);
    void mixer_attn(const Block& b, int pos, int T);
    void attn_layer(const AttnW& a, const AttnCache& c, int pos, int T, bool attend);
    void moe(const Block& b, int T);
    void route_early(const Block& b, int T);
    const uint8_t** card_table_d_ = nullptr;
    const uint8_t** card_table_h_ = nullptr;
    int* card_ids_h_ = nullptr;
    int card_pending_ = 0;
    void refresh_card_table();
    // the MTP block (mtp.cu): its residual for n pairs, its cell rows from pos, one draft (hidden and logits out), and
    // the rows a forward pass of T tokens makes
    void mtp_in(const uint16_t* emb, const float* h, int hs, int n);
    void mtp_rows(const uint16_t* emb, const float* h, int hs, int pos, int n);
    void mtp_draft(const uint16_t* emb, const float* h, int pos, float* h_out, float* logits);
    void mtp_after(int T);
    void moe_pairs(int layer,
                   int T);  // a decode-sized step's routed experts of MoE layer `layer` (the MTP block's: the last)
    void experts_gpu(int T, cudaStream_t s);
    void experts_cpu();
    void shared_expert(const MoeW& m, int T);
    void moe_tail(const Block& b, int T, bool cpu);
    void plain_block(size_t bi);
    void seg_pre(int i);
    void seg_post(int i);
    void capture(std::vector<cudaGraphExec_t>& out, int n, void (Engine::*seg)(int));
    void decode_tokens(const int32_t* toks, int T);
    void head(int T, bool verify);  // the output head's logits (forward.cu)
    void moe_grouped(const Block& b, int T);
    void moe_plan(const Block& b, int T);
    void dense(const Block& b, int T);
    void forward(const int32_t* tokens, int T);
    void preload();
    void save_hits() const;
    void watch();      // the RAM floor between calls
    void live_tick();  // the console's live document, when one is due (the thread that runs the engine)

    Options o_;
    std::unique_ptr<Checkpoint> ck_;
    std::vector<Block> blocks_;
    std::vector<BlockW> bw_;
    std::vector<GdpW> gdp_;
    std::vector<AttnW> attn_;
    std::vector<MoeW> moe_;
    MtpW mtp_{};             // with o_.mtp: its experts are the store's layer moe_.size()
    AttnCache mtp_cache_{};  // the MTP block's attention cells: row p from the hidden at p and the token at p+1
    bool drafting_ = false;  // the MTP block's cells kept up as tokens are read
    int verifying_ = 0;      // a verification's token count while it reads (the GDP layers keep each prefix's state)
    int vread_ = 0;          // the last verification's token count, until accept()
    float *vsnap_S_ = nullptr, *vsnap_h_ = nullptr, *vlogits_ = nullptr;
    float *vcand_v_ = nullptr, *vtop_v_ = nullptr;  // a verification's rows' top logits: the parts', the rows'
    int *vcand_i_ = nullptr, *vtop_i_ = nullptr;
    void verify_pass(const int32_t* tokens, int T);
    int mtp_wait_ = -2;  // the cell row that waits for the next token (its hidden in mtp_h_)
    float *mtp_e_ = nullptr, *mtp_pair_ = nullptr, *mtp_u_ = nullptr, *mtp_h_ = nullptr, *mtp_o_ = nullptr;
    float* mtp_logits_ = nullptr;
    std::vector<DenseW> dense_;
    Mat out_;
    Mat draft_head_;  // with the MTP block: the output head in 4 bits, for drafts only (verification uses out_)
    static constexpr int DV_CAP = 65536;              // the draft vocabulary's most rows
    std::vector<int> dv_ids_;                         // o_.draft_vocab: the rows a draft's head reads, the file's first
    std::vector<uint8_t> dv_in_;                      // by token: listed
    size_t dv_base_ = 0, dv_seen_ = 0, dv_sent_ = 0;  // the file's rows, hist_ tokens listed, rows on the card
    int *dv_ids_d_ = nullptr, *dv_n_d_ = nullptr;
    void load_draft_vocab();
    void sync_draft_vocab();
    float *final_norm_ = nullptr, *readout_ = nullptr;
    const uint16_t* emb_ = nullptr;
    std::vector<void*> allocs_;
    cudaStream_t st_ = nullptr;
    cudaStream_t side_ = nullptr;  // a one-graph step's routed experts in VRAM, beside the mixer
    cudaEvent_t fork_ = nullptr, join_ = nullptr;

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
    std::vector<int32_t> hist_;  // the tokens read, to the furthest written (past pos_ after a restore)

    // workspaces: a span (layer by layer), a mixer chunk, a decode-sized step
    static constexpr int SCORE_Q = 64;       // index queries scored at a time
    static constexpr int LOAD_THREADS = 16;  // threads reading experts from the checkpoint into RAM (8: 2.5 GiB/s)
    static constexpr int PMAX = 8192;        // routed (token, expert) pairs one grouped matmul takes
    // from this many tokens a span reads the next layer's experts ahead (shorter spans use too few of them: a 672-token
    // prompt used 899 of 4,360 read ahead; a 6,501-token one is faster with them)
    static constexpr int PREFETCH_T = 4096;
    // past this many tokens a 12.5-bit matmul widens its matrix to BF16 first (18528 x 3072: 256 tokens 0.94 ms direct,
    // 1.14 widened; 1024 tokens 4.06 direct, 3.93 widened)
    static constexpr int C12_WIDEN_T = 768;
    // the attention caches (and the index scores) grow with the conversation: each array's addresses reserved for
    // o_.ctx positions, memory mapped for kv_cap_ of them in o_.kv_step blocks, taken from the resident expert slots
    std::vector<std::pair<std::unique_ptr<Vmem>, uint64_t>> kv_mem_;  // each array and its bytes a position
    std::unique_ptr<Vmem> pool_mem_;
    std::unique_ptr<Vision> vision_;           // built at the first image (its tensors checked)
    std::unique_ptr<Vmem> vis_mem_, img_mem_;  // an encode's work buffer; the encoded rows not read yet
    int img_n_ = 0, img_used_ = 0;             // rows encoded, rows a feed has read
    int* img_pos_d_ = nullptr;                 // a chunk's image token positions
    struct SpanWs {
        std::unique_ptr<Vmem> m;
        uint64_t per, floor;  // bytes a row; bytes it keeps mapped at least
    };
    std::vector<SpanWs> span_mem_;  // the workspaces a prompt span's rows fill (mapped for the rows in use)
    int span_rows_ = 0;             // rows they map now
    bool span_hold_ = false;
    int span_res_ = -1;              // resident slots before a span took room from the pool (-1: none taken)
    int kv_cap_ = 0, pool_res_ = 0;  // positions the caches hold; resident slots the pool was made with
    std::map<int, int> res_at_;      // resident slots the pool had at each cache size it grew from
    uint64_t kv_bytes(int cap) const;
    void kv_fit(int need);
    /// the span workspaces mapped for `rows` (at least the decode-sized steps'): more taken from the expert pool's top
    /// (its experts leave VRAM first), the room given back when they shrink to the decode-sized rows
    void span_fit(int rows);
    void drop_graphs();
    float *R_, *rx_, *xn_, *u_, *u2_, *sh_, *rl_, *acc_, *accn_, *wts_, *y_;
    float* jit_ = nullptr;
    float *xm_, *um_, *proj_, *conv_, *og_, *ax_, *xq_, *qi_, *wi_, *ao_, *gdp_sc_, *attn_part_, *ff_, *scores_, *h_,
        *logits_;
    int *sel_, *topk_work_, *ids_, *next_, *tok_d_, *pair_d_;
    float* next_p_ = nullptr;  // a draft's probability under the drafter
    uint16_t *xb_, *latb_, *hb_, *emb_d_, *emb_h_ = nullptr;
    int8_t *x8_ = nullptr, *lat8_ = nullptr;  // int8: a prompt's activations and their scales (gemm.cuh quant8)
    float *x8s_ = nullptr, *lat8s_ = nullptr, *h8s_ = nullptr;
    uint8_t* h8_ = nullptr;
    uint16_t* wide_ = nullptr;  // a 12.5-bit matrix back in BF16, for a prompt's matmul
    uint64_t wide_bytes_ = 0;   // the largest 12.5-bit matrix in BF16
    GemmTile* tiles_d_;
    int *ids_h_ = nullptr, *tok_h_ = nullptr, *pair_h_ = nullptr;
    GemmTile* tiles_h_ = nullptr;
    std::vector<GemmBatch> batches_;
    int ntiles_ = 0;
    bool planned_ = false;  // a prompt span's experts were requested while its mixer ran
    const uint8_t** slots_h_ = nullptr;
    const uint8_t** slots_d_;
    int *cpu_h_ = nullptr, *cpu_d_ = nullptr;  // pair -> its row of ycpu_h_ when the CPU computed it, else -1 (copied
                                               // with the slots, which they follow in the same buffer)

    // routed experts: VRAM resident set + prompt bank, pinned RAM, the checkpoint
    uint8_t* pool_ = nullptr;
    std::unique_ptr<Store> store_;
    std::vector<uint32_t> uses_;                              // tokens routed to each expert
    double ram_checked_ = 0;                                  // when the RAM floor was last checked
    double idle_since_ = 0;                                   // when the last call ended
    std::unique_ptr<Live> live_;                              // the console's live document (live.hpp)
    double live_t0_ = 0;                                      // when the engine opened
    bool live_busy_ = false;                                  // a call runs
    int live_left_ = 0;                                       // prompt tokens of the current call not read yet
    uint64_t live_read_ = 0, live_gen_ = 0, live_since_ = 0;  // tokens read, decoded, decoded since the last prompt
    std::recursive_mutex run_mu_;  // held by every call that touches the session or the GPU, or by the watcher
    std::mutex watch_mu_;
    std::condition_variable watch_cv_;
    bool watch_stop_ = false;
    std::thread watch_;
    int* pos_d_ = nullptr;            // device: the position the attention kernels start at (and a second one)
    int* pos_h_ = nullptr;            // pinned: the decoding position a captured graph copies to pos_d_
    bool capturing_ = false;          // a decoding graph is being captured
    std::vector<size_t> moe_blocks_;  // the blocks with an MoE
    // a decoding step in one graph (o_.one_graph, by token count): each MoE block's routes leave through pinned memory
    // (bell_h_), the host computes the CPU's pairs and answers (done_h_); the experts in VRAM come from table_d_, a
    // copy of Store::vram_table made before the step
    cudaGraphExec_t one_[VMAX + 1] = {};
    cudaGraphExec_t dgraph_[2] = {};  // a draft step: from the verification's hidden, from the last draft's
    std::vector<int> mtp_promote_;
    int32_t* drafted_h_ = nullptr;
    void draft_graph(int from_draft);
    int draft_one_graph(int step, float* p);
    const uint8_t** table_d_ = nullptr;
    const uint8_t** table_h_ = nullptr;
    int nkeys_ = 0;
    unsigned *bell_h_ = nullptr, *done_h_ = nullptr;
    unsigned *seq_h_ = nullptr, *seq_d_ = nullptr;  // the step's number, copied in by the graph
    unsigned seq_ = 0;
    int* nmiss_d_ = nullptr;  // the CPU's pairs of the MoE block in flight
    int* rids_h_ = nullptr;
    unsigned long long* waited_h_ = nullptr;  // ns the GPU waited for the host: its CPU experts, the RAM pairs' slots
    // o_.gpu_ram, per MoE block: the RAM slots of the pairs the GPU computes, the step whose slots they are
    const uint8_t** rslots_h_ = nullptr;
    unsigned* rbell_h_ = nullptr;
    RamList* rlist_d_ = nullptr;  // the block in flight's, on the card
    std::vector<int> promote_;
    void round_graph();
    void decode_round(const int32_t* toks, int T);
    void answer(int i);
    void wait_bell(int i);
    void cpu_jobs(int layer, const int* ids);
    void give_gpu(int i);
    // a decoding step's graphs (seg_pre, seg_post) by its token count: 1, or a verification's
    std::vector<cudaGraphExec_t> pre_[VMAX + 1], post_[VMAX + 1];
    int gt_ = 1;  // the token count of the decoding step captured or run
    std::unique_ptr<CpuExperts> cpu_;
    float *lat_h_ = nullptr, *ycpu_h_ = nullptr;  // pinned: routed latents, the CPU's expert outputs
    cudaEvent_t routed_ = nullptr;                // a decode-sized step's routing is on the host side
    std::vector<CpuJob> jobs_;                    // the CPU's jobs of the current step whose experts are in RAM
    std::vector<int> jobs_pair_;                  // each one's first pair
    std::vector<CpuJob> late_;                    // and those whose experts are still being read (late_keys_: which)
    std::vector<int> late_keys_;
    std::vector<int> miss_;  // the routed pairs the CPU computes in the current step
    Stats stats_;
};

}  // namespace m5
