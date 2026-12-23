#pragma once
#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <cstdio>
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
    std::string dir;
    int ctx = 32768;
    int kv_step = 65536;
    double kv_idle_s = 300;
    int watch_ms = 1000;
    int64_t vram_keep_mib = 2560;
    int64_t ram_keep_mib = 4096;
    int64_t ram_max_mib = 0;
    std::string mtp_file;
    std::string draft_vocab;
    int draft_vocab_n = 16384;
    std::string hits;
    std::string experts;
    std::string route_trace;
    int chunk = 64;
    int mix = 512;
    int span = 8192;
    bool act8 = false;
    bool int8 = false;
    int heat_half_life = 1024;
    double heat_margin = 1.15;
    bool draft_card = false;
    bool draft_sample = false;
    bool ram_copies = false;
    int cpu_threads = 12;
    int mv_max = 8;
    float jitter = 0;
    bool bf16_all = false;
    bool graphs = true;
    int prompt_ram = 0;
    int small_prompt = 0;
    int span_cpu = 0;
    bool one_graph = false;
    bool rough_head = false;
    float rough_margin = 4.f;
    int gpu_ram = 0;
    bool stream_prio = false;
    bool profile = false;
    int q8 = 0;
    bool c12 = true;
    bool mtp = true;
};

struct Stats {
    uint64_t expert_uses = 0, cpu_experts = 0, gpu_ram_experts = 0, draft_skipped = 0;
    uint64_t cpu_cols = 0, cpu_cols_read = 0, span_cpu_pairs = 0;
    double t_route = 0, t_ram = 0, t_cpu = 0;
    double t_bank = 0;
    double t_gdp = 0, t_attn = 0, t_moe = 0, t_dense = 0;
    double g_pre = 0, g_post = 0, g_gap = 0;
    double g_wait = 0;
    int rough_rows = 0, rough_full = 0;
};

class Engine {
public:
    explicit Engine(const Options& o);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    int feed(const int32_t* tokens, int n, float* logits = nullptr);
    void reset();
    int encode_image(const float* pixels, int h, int w, int skip);
    void drop_images();
    bool has_vision() const;
    void save(int id);
    void restore(int id);
    int position() const { return pos_; }
    void park(const std::vector<int>& ids, const std::vector<int32_t>& pending, const std::string& path);
    struct Unparked {
        int position, which;
        std::vector<int32_t> pending;
    };
    Unparked unpark(const std::string& path, int upto, const std::vector<int>& ids);
    bool has_checkpoint(int id) const { return snaps_.count(id) > 0; }
    const std::vector<int32_t>& history() const { return hist_; }
    uint64_t state_hash();
    double mtp_agreement(const int32_t* tokens, int n, int from);
    void last_rows(int T, float* hidden, int32_t* picks, float* top_v = nullptr, int32_t* top_i = nullptr);
    void hold_span(bool on) { span_hold_ = on; }
    // the MTP block's cells fill as a conversation is read, so drafting is set before it
    void set_drafting(bool on) { drafting_ = on && o_.mtp; }
    bool drafting() const { return drafting_; }
    static constexpr int VMAX = 4;
    static constexpr int MAX_IMAGE_ROWS = 8 * 55 * 55;
    int draft(int32_t tok, int step, float* p = nullptr);
    void draft_top(float* v, int32_t* ids) const;
    void verify(const int32_t* tokens, int T, float* logits);
    void verify_top(const int32_t* tokens, int T, float* top_v, int32_t* top_i);
    void verified_logits(float* logits);
    void accept(int k);
    std::pair<double, std::string> check_proj(int T);
    int expert_slots() const { return store_->resident_slots(); }
    int ram_slots() const { return store_->ram_slots(); }
    const StoreStats& store_stats() const { return store_->stats(); }
    int resident_experts() const { return store_->resident_slots(); }
    const Stats& stats() {
        if (waited_h_) stats_.g_wait = waited_h_[0] * 1e-9;
        return stats_;
    }
    const std::vector<uint32_t>& expert_uses() const { return uses_; }
    int expert_tiers(uint8_t* out, int cap) const { return store_->tiers(out, cap); }

private:
    struct GdpW {
        // beta and decay stay BF16: they set how fast the state decays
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
        Mat lin;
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
    Mat upload_q8(const std::vector<const Tensor*>& parts, int cols, int bit);
    Mat to_int8(const std::vector<const Tensor*>& parts, int cols);
    Mat upload_q4(const Tensor& t, int cols);
    RoughMat upload_rough(const Tensor& t);
    Mat upload_fp8(const std::vector<std::pair<const Tensor*, const Tensor*>>& parts, int cols);
    float* upload_f32(const Tensor& t);
    void upload_f32_to(float* d, const Tensor& t);
    void* dalloc(uint64_t bytes);
    void h2d(void* dst, const void* src, uint64_t bytes);
    void alloc_state();
    void proj(const Mat& m, const float* x, int xs, float* y, int ys, int T);
    int planes() const { return o_.act8 ? 1 : 2; }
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
    void mtp_in(const uint16_t* emb, const float* h, int hs, int n);
    void mtp_rows(const uint16_t* emb, const float* h, int hs, int pos, int n);
    void mtp_draft(const uint16_t* emb, const float* h, int pos, float* h_out, float* logits);
    void mtp_after(int T);
    void moe_pairs(int layer, int T);
    void experts_gpu(int T, cudaStream_t s);
    void experts_cpu(bool draft = false);
    void shared_expert(const MoeW& m, int T);
    void moe_tail(const Block& b, int T, const int* cpu, const float* ycpu);
    void plain_block(size_t bi);
    void seg_pre(int i);
    void seg_post(int i);
    void capture(std::vector<cudaGraphExec_t>& out, int n, void (Engine::*seg)(int));
    void decode_tokens(const int32_t* toks, int T);
    void head(int T, bool verify);
    void moe_grouped(const Block& b, int T);
    void experts_batches(int T, size_t b0, size_t b1);
    void moe_plan(const Block& b, int T);
    void dense(const Block& b, int T);
    void forward(const int32_t* tokens, int T);
    void preload();
    void save_hits() const;
    void watch();
    void live_tick();

    Options o_;
    std::unique_ptr<Checkpoint> ck_;
    std::vector<Block> blocks_;
    std::vector<BlockW> bw_;
    std::vector<GdpW> gdp_;
    std::vector<AttnW> attn_;
    std::vector<MoeW> moe_;
    MtpW mtp_{};  // its experts are the store's last layer
    AttnCache mtp_cache_{};
    bool drafting_ = false;
    int verifying_ = 0;
    int vread_ = 0;
    float *vsnap_S_ = nullptr, *vsnap_h_ = nullptr, *vlogits_ = nullptr;
    float *vcand_v_ = nullptr, *vtop_v_ = nullptr;
    int *vcand_i_ = nullptr, *vtop_i_ = nullptr;
    void verify_pass(const int32_t* tokens, int T);
    int mtp_wait_ = -2;
    float *mtp_e_ = nullptr, *mtp_pair_ = nullptr, *mtp_u_ = nullptr, *mtp_h_ = nullptr, *mtp_o_ = nullptr;
    float* mtp_logits_ = nullptr;
    std::vector<DenseW> dense_;
    Mat out_;
    Mat draft_head_;
    RoughHead rough_{};
    int* rough_count_h_ = nullptr;
    static constexpr int DV_CAP = 65536;
    std::vector<int> dv_ids_;
    std::vector<uint8_t> dv_in_;
    size_t dv_base_ = 0, dv_seen_ = 0, dv_sent_ = 0;
    float *dtop_v_ = nullptr, *dtop_hv_ = nullptr;
    int *dtop_i_ = nullptr, *dtop_hi_ = nullptr;
    int *dv_ids_d_ = nullptr, *dv_n_d_ = nullptr;
    void load_draft_vocab();
    void sync_draft_vocab();
    float *final_norm_ = nullptr, *readout_ = nullptr;
    const uint16_t* emb_ = nullptr;
    std::vector<void*> allocs_;
    cudaStream_t st_ = nullptr;
    cudaStream_t side_ = nullptr;
    cudaEvent_t fork_ = nullptr, join_ = nullptr;

    float *gdp_S_ = nullptr, *gdp_hist_ = nullptr;
    struct Snap {
        int pos;
        float *S, *hist;
    };
    std::map<int, Snap> snaps_;
    void drop_snap(std::map<int, Snap>::iterator it);
    std::vector<AttnCache> cache_;
    int pos_ = 0;
    int64_t pclock_ = 0;
    std::FILE* trace_ = nullptr;
    std::vector<int16_t> trace_ids_;
    std::vector<int32_t> hist_;

    static constexpr int SCORE_Q = 64;
    static constexpr int LOAD_THREADS = 16;  // 8 read only 2.5 GiB/s
    static constexpr int PMAX = 8192;
    // from this many tokens a span reads the next layer's experts ahead (shorter spans use too few of them: a 672-token
    // prompt used 899 of 4,360 read ahead; a 6,501-token one is faster with them)
    static constexpr int PREFETCH_T = 4096;
    // past this many tokens a 12.5-bit matmul widens its matrix to BF16 first (18528 x 3072: 256 tokens 0.94 ms direct,
    // 1.14 widened; 1024 tokens 4.06 direct, 3.93 widened)
    static constexpr int C12_WIDEN_T = 768;
    std::vector<std::pair<std::unique_ptr<Vmem>, uint64_t>> kv_mem_;
    std::unique_ptr<Vmem> pool_mem_;
    std::unique_ptr<Vision> vision_;
    std::unique_ptr<Vmem> vis_mem_, img_mem_;
    int img_n_ = 0, img_used_ = 0;
    int* img_pos_d_ = nullptr;
    struct SpanWs {
        std::unique_ptr<Vmem> m;
        uint64_t per, floor;
    };
    std::vector<SpanWs> span_mem_;
    int span_rows_ = 0;
    bool span_hold_ = false;
    int span_res_ = -1;
    int kv_cap_ = 0, pool_res_ = 0;
    std::map<int, int> res_at_;
    uint64_t kv_bytes(int cap) const;
    void kv_fit(int need);
    void span_fit(int rows);
    void drop_graphs();
    float *R_, *rx_, *xn_, *u_, *u2_, *sh_, *rl_, *acc_, *accn_, *wts_, *y_;
    float* jit_ = nullptr;
    float *xm_, *um_, *proj_, *conv_, *og_, *ax_, *xq_, *qi_, *wi_, *ao_, *gdp_sc_, *attn_part_, *ff_, *scores_, *h_,
        *logits_;
    int *sel_, *topk_work_, *ids_, *next_, *tok_d_, *pair_d_;
    float* next_p_ = nullptr;
    uint16_t *xb_, *latb_, *hb_, *emb_d_, *emb_h_ = nullptr;
    int8_t *x8_ = nullptr, *lat8_ = nullptr;
    float *x8s_ = nullptr, *lat8s_ = nullptr, *h8s_ = nullptr;
    uint8_t* h8_ = nullptr;
    uint16_t* wide_ = nullptr;
    uint64_t wide_bytes_ = 0;
    GemmTile* tiles_d_;
    int *ids_h_ = nullptr, *tok_h_ = nullptr, *pair_h_ = nullptr;
    GemmTile* tiles_h_ = nullptr;
    std::vector<GemmBatch> batches_;
    int ntiles_ = 0;
    size_t batches_ready_ = 0;
    bool planned_ = false;
    const uint8_t** slots_h_ = nullptr;
    const uint8_t** slots_d_;
    int *cpu_h_ = nullptr, *cpu_d_ = nullptr;  // follows the slots in one buffer: one copy moves both

    uint8_t* pool_ = nullptr;
    std::unique_ptr<Store> store_;
    std::vector<uint32_t> uses_;
    double ram_grown_ = 0;
    double ram_checked_ = 0;
    double idle_since_ = 0;
    std::unique_ptr<Live> live_;
    double live_t0_ = 0;
    bool live_busy_ = false;
    int live_left_ = 0;
    uint64_t live_read_ = 0, live_gen_ = 0, live_since_ = 0;
    std::recursive_mutex run_mu_;  // held by every call that touches the session or the GPU, or by the watcher
    std::mutex watch_mu_;
    std::condition_variable watch_cv_;
    bool watch_stop_ = false;
    std::thread watch_;
    int* pos_d_ = nullptr;
    int* pos_h_ = nullptr;
    bool capturing_ = false;
    std::vector<size_t> moe_blocks_;
    cudaGraphExec_t one_[VMAX + 1] = {};
    cudaGraphExec_t dgraph_[2] = {};
    std::vector<int> mtp_promote_;
    int32_t* drafted_h_ = nullptr;
    void draft_graph(int from_draft);
    void draft_top_n(bool listed);
    int draft_one_graph(int step, float* p);
    const uint8_t** table_d_ = nullptr;
    const uint8_t** table_h_ = nullptr;
    int nkeys_ = 0;
    unsigned *bell_h_ = nullptr, *done_h_ = nullptr;
    unsigned *seq_h_ = nullptr, *seq_d_ = nullptr;
    unsigned seq_ = 0;
    int* nmiss_d_ = nullptr;
    int* rids_h_ = nullptr;
    unsigned long long* waited_h_ = nullptr;
    const uint8_t** rslots_h_ = nullptr;
    unsigned* rbell_h_ = nullptr;
    RamList* rlist_d_ = nullptr;
    std::vector<int> promote_;
    void round_graph();
    void decode_round(const int32_t* toks, int T);
    void answer(int i);
    void trace_routes(int kind, int layer, int T, const int* ids);
    void wait_bell(int i);
    void cpu_jobs(int layer, const int* ids, const float* lat, float* ycpu);
    void span_cpu_pick(int layer, const int* count, bool* cpu);
    void span_cpu_start(int layer, int T, const bool* cpu);
    void span_cpu_late(int T);
    void give_gpu(int i);
    std::vector<cudaGraphExec_t> pre_[VMAX + 1], post_[VMAX + 1];
    int gt_ = 1;
    std::unique_ptr<CpuExperts> cpu_;
    float *lat_h_ = nullptr, *ycpu_h_ = nullptr;
    static constexpr int SPAN_CPU_T = 2048, SPAN_CPU_ROWS = 4096;
    float *slat_h_ = nullptr, *sycpu_h_ = nullptr;
    int *scpu_h_ = nullptr, *scpu_d_ = nullptr;
    bool span_cpu_ = false;
    bool span_cpu_on(int T) const { return o_.span_cpu > 0 && T > o_.chunk && T <= SPAN_CPU_T; }
    cudaEvent_t routed_ = nullptr;
    std::vector<CpuJob> jobs_;
    std::vector<int> jobs_pair_;
    std::vector<CpuJob> late_;
    std::vector<int> late_keys_;
    std::vector<int> miss_;
    Stats stats_;
};

}  // namespace m5
