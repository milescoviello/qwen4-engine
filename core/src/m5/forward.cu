// forward.cu - one forward pass over up to a span of tokens, block by block: each mixer in chunks (its recurrent state
// and attention cells carry from chunk to chunk), each MoE over the whole span (a few tokens: an expert matvec per
// routed pair; more: the pairs grouped by expert, each expert read once).
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "c12.cuh"
#include "engine.hpp"

namespace m5 {

using namespace geo;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

double Engine::sync_now() {
    ck_cuda(cudaStreamSynchronize(st_), "profile");
    return now_s();
}

void Engine::proj(const Mat& m, const float* x, int xs, float* y, int ys, int T) {
    if (T <= o_.mv_max) return mv(m, x, xs, y, ys, T, st_);
    if (o_.int8 && m.fmt == Fmt::Q8) {
        quant8(x, xs, x8_, x8s_, m.cols, T, st_);
        return gemm8(GemmW{WFmt::Q8, m.rows, m.cols, m.w, m.s, m.f, 1}, x8_, x8s_, T, y, ys, st_);
    }
    split_bf16(x, xs, xb_, m.cols, T, st_);
    // many tokens: decoding the 12.5 bits once beats decoding them in every token tile (a tile of 64 tokens each)
    if (m.fmt == Fmt::C12 && T > C12_WIDEN_T) {
        c12_to_bf16(static_cast<const uint8_t*>(m.w), wide_, m.rows, m.cols, st_);
        return gemm(GemmW{WFmt::BF16, m.rows, m.cols, wide_, nullptr, nullptr, planes()}, xb_, m.cols, T, y, ys, st_);
    }
    const WFmt f = m.fmt == Fmt::BF16  ? WFmt::BF16
                   : m.fmt == Fmt::FP8 ? WFmt::FP8
                   : m.fmt == Fmt::C12 ? WFmt::C12
                                       : WFmt::Q8;
    gemm(GemmW{f, m.rows, m.cols, m.w, m.s, m.f, planes()}, xb_, m.cols, T, y, ys, st_);
}

std::pair<double, std::string> Engine::check_proj(int T) {
    std::vector<std::pair<const Mat*, std::string>> mats;
    for (size_t i = 0; i < gdp_.size(); ++i) {
        for (const auto& [m, first] : gdp_[i].proj)
            mats.push_back({&m, "gdp proj " + std::to_string(i) + " from row " + std::to_string(first)});
        mats.push_back({&gdp_[i].pbd, "gdp beta decay " + std::to_string(i)});
        mats.push_back({&gdp_[i].wo, "gdp wo " + std::to_string(i)});
    }
    for (size_t i = 0; i < attn_.size(); ++i)
        for (auto [m, n] : {std::pair<const Mat*, const char*>{&attn_[i].x8, "attn x8 "},
                            {&attn_[i].xb, "attn xb "},
                            {&attn_[i].qb, "attn qb "},
                            {&attn_[i].wo, "attn wo "}})
            mats.push_back({m, n + std::to_string(i)});
    for (size_t i = 0; i < moe_.size(); ++i)
        for (auto [m, n] : {std::pair<const Mat*, const char*>{&moe_[i].rx, "moe rx "},
                            {&moe_[i].up, "moe up "},
                            {&moe_[i].sh1, "moe sh1 "},
                            {&moe_[i].sh2, "moe sh2 "}})
            mats.push_back({m, n + std::to_string(i)});
    for (size_t i = 0; i < dense_.size(); ++i) {
        mats.push_back({&dense_[i].w1, "dense w1 " + std::to_string(i)});
        mats.push_back({&dense_[i].w2, "dense w2 " + std::to_string(i)});
    }
    std::pair<double, std::string> worst{0.0, ""};
    for (auto& [m, name] : mats) {
        std::vector<float> x(size_t(T) * m->cols);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(std::sin(0.7 * i + m->rows) * (1 + (i % 7)));
        ck_cuda(cudaMemcpyAsync(sh_, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st_), "check");
        mv(*m, sh_, m->cols, u_, m->rows, T, st_);
        const int keep = o_.mv_max;
        o_.mv_max = 0;
        proj(*m, sh_, m->cols, y_, m->rows, T);
        o_.mv_max = keep;
        std::vector<float> a(size_t(T) * m->rows), b(a.size());
        ck_cuda(cudaMemcpyAsync(a.data(), u_, a.size() * 4, cudaMemcpyDeviceToHost, st_), "check");
        ck_cuda(cudaMemcpyAsync(b.data(), y_, b.size() * 4, cudaMemcpyDeviceToHost, st_), "check");
        ck_cuda(cudaStreamSynchronize(st_), "check");
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) num += double(a[i] - b[i]) * (a[i] - b[i]), den += double(a[i]) * a[i];
        double r = std::sqrt(num / (den > 0 ? den : 1));
        if (r > worst.first) worst = {r, name};
    }
    return worst;
}

void Engine::mixer_gdp(const Block& b, int T) {
    const GdpW& g = gdp_[b.gdp];
    for (const auto& [m, first] : g.proj) proj(m, xm_, E, proj_ + first, GPROJ, T);
    proj(g.pbd, xm_, E, proj_ + GCONV + GO, GPROJ, T);
    // a verification keeps the state after each of its tokens (the first k stay)
    float* sh = verifying_ ? vsnap_h_ + uint64_t(b.gdp) * (VMAX - 1) * 3 * GCONV : nullptr;
    float* ss = verifying_ ? vsnap_S_ + uint64_t(b.gdp) * (VMAX - 1) * GH * GK * GV : nullptr;
    gdp_conv(proj_, gdp_hist_ + uint64_t(b.gdp) * 3 * GCONV, g.conv, conv_, T, st_, sh);
    gdp_step(conv_, proj_, g.a_log, g.dt_bias, gdp_S_ + uint64_t(b.gdp) * GH * GK * GV, ao_, gdp_sc_, T, st_, ss);
    gdp_gate_norm(ao_, proj_, g.o_norm, og_, T, st_);
    proj(g.wo, og_, GO, um_, E, T);
}

// pos: the chunk's first position; in a captured decoding graph the position comes from pos_h_ (copied at its start),
// and every key the context may hold is scored (the kernels see which they need)
void Engine::mixer_attn(const Block& b, int pos, int T) {
    attn_layer(attn_[b.attn], cache_[b.attn], pos, T, true);
}

// a sparse attention layer on xm_ (T tokens from pos): their cells into c, and with `attend` its output to um_
void Engine::attn_layer(const AttnW& a, const AttnCache& c, int pos, int T, bool attend) {
    if (!capturing_) set_int(pos_d_, pos, st_);
    const int pos_max = capturing_ ? kv_cap_ - T : pos;
    proj(a.x8, xm_, E, ax_, AXR, T);
    proj(a.xb, xm_, E, ax_ + AQ + AKV, AXR, T);
    layernorm(xm_, E, a.qn_w, a.qn_b, xq_, E, E, T, IEPS, st_);
    proj(a.qb, xq_, E, qi_, IH * ID, T);
    index_query(qi_, ax_, wi_, T, st_);
    attn_store(ax_, a.kn_w, a.kn_b, c, pos_d_, pos_max, T, st_);
    if (!attend) return;
    for (int s0 = 0; s0 < T; s0 += SCORE_Q) {
        int n = T - s0 < SCORE_Q ? T - s0 : SCORE_Q;
        if (!capturing_ && pos + s0 + n <= TOPK) continue;
        if (s0 > 0) set_int(pos_d_ + 1, pos + s0, st_);
        const int* p = s0 > 0 ? pos_d_ + 1 : pos_d_;
        index_scores(qi_ + uint64_t(s0) * IH * ID, wi_ + s0 * IH, c, p, pos_max + s0, n, scores_, kv_cap_, st_);
        topk(scores_, kv_cap_, p, n, sel_ + uint64_t(s0) * TOPK, topk_work_, st_);
    }
    attn(ax_, c, sel_, pos_d_, T, ao_, attn_part_, st_);
    proj(a.wo, ao_, AQ, um_, E, T);
}

// a decode-sized step's routing, from the residual before the mixer: on the host side while the mixer runs
void Engine::route_early(const Block& b, int T) {
    const MoeW& m = moe_[b.moe_i];
    proj(m.rx, rx_, E, rl_, RX, T);
    route(rl_, RX, m.bias, ids_, wts_, T, st_);
    ck_cuda(cudaMemcpyAsync(ids_h_, ids_, uint64_t(T) * K * 4, cudaMemcpyDeviceToHost, st_), "ids");
    ck_cuda(cudaMemcpy2DAsync(lat_h_, LAT * 4, rl_ + NE, RX * 4, LAT * 4, T, cudaMemcpyDeviceToHost, st_), "latents");
    // in a captured graph an external record, so the host can wait on it after each launch
    ck_cuda(
        capturing_ ? cudaEventRecordWithFlags(routed_, st_, cudaEventRecordExternal) : cudaEventRecord(routed_, st_),
        "event");
}

// a few tokens: the routed pairs whose experts are in VRAM an expert matvec each on the GPU, the others on the CPU
// from RAM (read from the checkpoint first when they are not there), each then promoted to VRAM in the background
void Engine::moe_pairs(int layer, int T) {
    const int P = T * K;
    store_->begin_step();
    miss_.clear();
    for (int p = 0; p < P; ++p) {
        slots_h_[p] = store_->vram(layer * NE + ids_h_[p]);
        cpu_h_[p] = slots_h_[p] ? -1 : int(miss_.size());
        if (!slots_h_[p]) miss_.push_back(p);
    }
    store_->fence(st_);
    for (int p : miss_) store_->prefetch_ram(layer * NE + ids_h_[p]);
    for (int p : miss_) store_->promote(layer * NE + ids_h_[p]);
    cpu_jobs(layer, ids_h_);
    stats_.expert_uses += P;
    // the slots and the pair table in one copy
    ck_cuda(cudaMemcpyAsync(slots_d_, slots_h_, uint64_t(o_.chunk) * K * (sizeof(void*) + sizeof(int)),
                            cudaMemcpyHostToDevice, st_),
            "slots");
}

// the CPU's pairs (miss_, routed to ids) by expert, up to CpuJob::MAX tokens a job (its weights read once for them
// all); the jobs whose experts are still being read go last (late_), so that nothing waits for a read before it must
void Engine::cpu_jobs(int layer, const int* ids) {
    jobs_.clear();
    std::vector<int> keys, first;
    std::vector<char> ready;
    for (size_t j = 0; j < miss_.size(); ++j) {
        const int p = miss_[j], key = layer * NE + ids[p];
        size_t k = 0;
        while (k < jobs_.size() && (keys[k] != key || jobs_[k].n == CpuJob::MAX)) ++k;
        if (k == jobs_.size()) {
            bool in_ram;
            const uint8_t* r = store_->ram_at(key, in_ram);
            jobs_.push_back({{r, r + W1B, r + DOWN}, 0, {}, {}});
            keys.push_back(key);
            first.push_back(p);
            ready.push_back(in_ram);
        }
        CpuJob& job = jobs_[k];
        job.lat[job.n] = lat_h_ + uint64_t(p / K) * LAT;
        job.y[job.n++] = ycpu_h_ + j * LAT;
    }
    late_.clear();
    late_keys_.clear();
    jobs_pair_.clear();
    size_t now = 0;
    for (size_t k = 0; k < jobs_.size(); ++k)
        if (ready[k])
            jobs_[now++] = jobs_[k], jobs_pair_.push_back(first[k]);
        else
            late_.push_back(jobs_[k]), late_keys_.push_back(keys[k]);
    jobs_.resize(now);
    stats_.cpu_experts += miss_.size();
}

// the CPU's routed pairs (the GPU's already launched): those whose experts are in RAM while the rest are read
void Engine::experts_cpu() {
    const double t0 = now_s();
    cpu_->run(jobs_);
    const double t1 = now_s();
    for (int key : late_keys_) store_->ram_wait(key);
    const double t2 = now_s();
    cpu_->run(late_);
    stats_.cpu_cols += uint64_t(jobs_.size() + late_.size()) * FE;
    stats_.cpu_cols_read = cpu_->cols_read();
    stats_.t_ram += t2 - t1;
    stats_.t_cpu += (t1 - t0) + (now_s() - t2);
}

// the routed pairs in VRAM (the others' slots are null: the CPU computes them)
void Engine::experts_gpu(int T, cudaStream_t s) {
    expert_up(slots_d_, rl_ + NE, RX, h_, T * K, s);
    expert_down(slots_d_, h_, y_, T * K, s);
}

// the shared expert on the post-mixer residual
void Engine::shared_expert(const MoeW& m, int T) {
    proj(m.sh1, xn_, E, sh_, SH, T);
    sqrelu(sh_, SH, SH, T, st_);
    proj(m.sh2, sh_, SH, u2_, E, T);
}

// the routed experts' weighted sum through the latent norm and up projection, plus the shared expert, into the
// residual streams
// cpu: a decoding step's, whose pairs the CPU computed read their rows in place (pinned host memory)
void Engine::moe_tail(const Block& b, int T, bool cpu) {
    const MoeW& m = moe_[b.moe_i];
    const BlockW& w = bw_[&b - blocks_.data()];
    moe_sum(y_, cpu ? cpu_d_ : nullptr, ycpu_h_, wts_, acc_, T, st_);
    rms(acc_, LAT, m.lat_norm, accn_, LAT, LAT, 1, T, EPS, st_);
    proj(m.up, accn_, LAT, u_, E, T);
    add(u_, E, u2_, E, E, T, st_);
    write(R_, u_, w.ffn_write, w.ffn_retain, T, st_);
}

void Engine::moe_plan(const Block& b, int T) {
    const int P = T * K;
    int count[NE] = {}, start[NE + 1];
    for (int p = 0; p < P; ++p) ++count[ids_h_[p]];
    start[0] = 0;
    for (int e = 0; e < NE; ++e) start[e + 1] = start[e] + count[e];
    int fill[NE];
    std::memcpy(fill, start, sizeof(fill));
    for (int p = 0; p < P; ++p) {
        int i = fill[ids_h_[p]]++;
        tok_h_[i] = p / K, pair_h_[i] = p;
    }
    store_->begin_step();
    stats_.expert_uses += P;
    // the experts RAM holds are claimed for this step before any read takes a RAM slot, which could be theirs
    const void* w[NE] = {};
    for (int e = 0; e < NE; ++e) {
        if (count[e] == 0) continue;
        const int key = b.moe_i * NE + e;
        w[e] = store_->vram(key);
        if (!w[e] && store_->in_ram(key)) w[e] = store_->bank(key);
    }
    for (int e = 0; e < NE; ++e)
        if (count[e] > 0 && !w[e]) w[e] = store_->bank(b.moe_i * NE + e);
    // at most PMAX pairs a batch (its hidden rows): a span past PMAX tokens can route more to one expert
    ntiles_ = plan_batches(start, NE, w, PMAX, tiles_h_, batches_);
    // the next MoE layer's experts come in from the checkpoint while this one computes (a span this long routes to
    // nearly all of them)
    if (T >= PREFETCH_T && b.moe_i + 1 < int(moe_.size()))
        store_->prefetch_layer((b.moe_i + 1) * NE, (b.moe_i + 2) * NE);
    planned_ = true;
}

// many tokens: the pairs grouped by expert, each expert loaded once and multiplied with all of its tokens
void Engine::moe_grouped(const Block& b, int T) {
    if (!planned_) moe_plan(b, T);
    planned_ = false;
    const int P = T * K, nt = ntiles_;
    const std::vector<GemmBatch>& batches = batches_;
    double t0 = now_s();
    store_->wait(st_);
    stats_.t_bank += now_s() - t0;
    ck_cuda(cudaMemcpyAsync(tok_d_, tok_h_, P * 4, cudaMemcpyHostToDevice, st_), "order");
    ck_cuda(cudaMemcpyAsync(pair_d_, pair_h_, P * 4, cudaMemcpyHostToDevice, st_), "order");
    ck_cuda(cudaMemcpyAsync(tiles_d_, tiles_h_, nt * sizeof(GemmTile), cudaMemcpyHostToDevice, st_), "tiles");
    if (o_.int8) {
        quant8(rl_ + NE, RX, lat8_, lat8s_, LAT, T, st_);
        for (const GemmBatch& bt : batches) {
            gemm8_experts_up(lat8_, lat8s_, tok_d_ + bt.base, tiles_d_ + bt.tile0, bt.ntiles, h8_, h8s_, st_);
            gemm8_experts_down(h8_, h8s_, pair_d_ + bt.base, tiles_d_ + bt.tile0, bt.ntiles, y_, st_);
        }
        return;
    }
    split_bf16(rl_ + NE, RX, latb_, LAT, T, st_);
    const uint64_t hplane = uint64_t(PMAX) * FE;
    for (const GemmBatch& bt : batches) {
        gemm_experts_up(latb_, T, tok_d_ + bt.base, tiles_d_ + bt.tile0, bt.ntiles, hb_, hplane, st_, planes());
        gemm_experts_down(hb_, hplane, pair_d_ + bt.base, tiles_d_ + bt.tile0, bt.ntiles, y_, st_, planes());
    }
}

void Engine::moe(const Block& b, int T) {
    const MoeW& m = moe_[b.moe_i];
    const BlockW& w = bw_[&b - blocks_.data()];
    read_rms(R_, w.ffn_read, w.ffn_norm, xn_, T, st_);
    const bool small = T <= o_.chunk;
    if (small) {
        double t0 = now_s();
        ck_cuda(cudaEventSynchronize(routed_), "route");
        stats_.t_route += now_s() - t0;
    } else if (!planned_) {
        proj(m.rx, rx_, E, rl_, RX, T);
        route(rl_, RX, m.bias, ids_, wts_, T, st_);
        ck_cuda(cudaMemcpyAsync(ids_h_, ids_, uint64_t(T) * K * 4, cudaMemcpyDeviceToHost, st_), "ids");
        ck_cuda(cudaStreamSynchronize(st_), "route");
    }
    // decoding's routing is what places the experts in the tiers (a prompt streams through the bank)
    if (small)
        for (int p = 0; p < T * K; ++p) ++uses_[b.moe_i * NE + ids_h_[p]], store_->hit(b.moe_i * NE + ids_h_[p]);
    if (small) {
        moe_pairs(b.moe_i, T);
        experts_gpu(T, st_);
    } else {
        moe_grouped(b, T);
    }
    // the shared expert on the GPU while the CPU computes the routed experts that are not in VRAM
    shared_expert(m, T);
    if (small) experts_cpu();
    moe_tail(b, T, small);
}

void Engine::dense(const Block& b, int T) {
    const DenseW& d = dense_[b.dense_i];
    const BlockW& w = bw_[&b - blocks_.data()];
    for (int c0 = 0; c0 < T; c0 += o_.mix) {
        int n = T - c0 < o_.mix ? T - c0 : o_.mix;
        float* R = R_ + uint64_t(c0) * WR * E;
        read_rms(R, w.ffn_read, w.ffn_norm, xm_, n, st_);
        proj(d.w1, xm_, E, ff_, FD, n);
        sqrelu(ff_, FD, FD, n, st_);
        proj(d.w2, ff_, FD, um_, E, n);
        write(R, um_, w.ffn_write, w.ffn_retain, n, st_);
    }
}

void Engine::forward(const int32_t* tokens, int T) {
    planned_ = false;
    std::vector<int> img;  // image tokens (negative ids): the next encoded rows in place of their embeddings
    for (int t = 0; t < T; ++t) {
        if (tokens[t] >= V) throw std::runtime_error("token id out of range");
        if (tokens[t] < 0)
            img.push_back(t);
        else
            std::memcpy(emb_h_ + uint64_t(t) * E, emb_ + uint64_t(tokens[t]) * E, E * 2);
    }
    ck_cuda(cudaMemcpyAsync(emb_d_, emb_h_, uint64_t(T) * E * 2, cudaMemcpyHostToDevice, st_), "embed");
    if (!img.empty()) {
        if (img_used_ + int(img.size()) > img_n_) throw std::runtime_error("image tokens without an encoded image");
        ck_cuda(cudaMemcpyAsync(img_pos_d_, img.data(), img.size() * 4, cudaMemcpyHostToDevice, st_), "image");
        image_rows(reinterpret_cast<const float*>(img_mem_->ptr()) + uint64_t(img_used_) * E, img_pos_d_,
                   int(img.size()), emb_d_, st_);
        img_used_ += int(img.size());
    }
    embed(emb_d_, T, R_, st_);
    if (jit_) add(R_, E, jit_, 0, E, T * WR, st_);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        live_tick();
        const Block& b = blocks_[bi];
        const BlockW& w = bw_[bi];
        if (b.mixer != Mixer::None) {
            // the routed experts read the residual from before the mixer
            if (b.moe) read_rms(R_, moe_[b.moe_i].sc_read, moe_[b.moe_i].sc_norm, rx_, T, st_);
            if (b.moe && T <= o_.chunk) route_early(b, T);
            const bool plan = b.moe && T > o_.chunk;
            if (plan) {
                const MoeW& m = moe_[b.moe_i];
                proj(m.rx, rx_, E, rl_, RX, T);
                route(rl_, RX, m.bias, ids_, wts_, T, st_);
                ck_cuda(cudaMemcpyAsync(ids_h_, ids_, uint64_t(T) * K * 4, cudaMemcpyDeviceToHost, st_), "ids");
                ck_cuda(cudaEventRecord(routed_, st_), "event");
            }
            for (int c0 = 0; c0 < T; c0 += o_.mix) {
                int n = T - c0 < o_.mix ? T - c0 : o_.mix;
                float* R = R_ + uint64_t(c0) * WR * E;
                read_rms(R, w.mix_read, w.mix_norm, xm_, n, st_);
                double t0 = o_.profile ? sync_now() : 0;
                if (b.mixer == Mixer::Gdp)
                    mixer_gdp(b, n);
                else
                    mixer_attn(b, pos_ + c0, n);
                if (o_.profile) (b.mixer == Mixer::Gdp ? stats_.t_gdp : stats_.t_attn) += sync_now() - t0;
                write(R, um_, w.mix_write, w.mix_retain, n, st_);
            }
            if (plan) {
                ck_cuda(cudaEventSynchronize(routed_), "route");
                moe_plan(b, T);
            }
        }
        double t0 = o_.profile ? sync_now() : 0;
        if (b.moe) moe(b, T);
        if (b.dense) dense(b, T);
        if (o_.profile) (b.moe ? stats_.t_moe : stats_.t_dense) += sync_now() - t0;
    }
    if (drafting_) {
        read_rms(R_, readout_, final_norm_, xn_, T, st_);  // every token's hidden, for the MTP block's cells
        mtp_after(T);
        head(T, verifying_ != 0);
    } else {
        read_rms(R_ + uint64_t(T - 1) * WR * E, readout_, final_norm_, xn_, 1, st_);
        head(1, false);
    }
}

// the output head over xn_'s T rows: a verification's logits of each token, the head read once (the multi-row matvec
// sums each row in the same order as one row alone), its last row the next token's logits; else the last row's alone
void Engine::head(int T, bool verify) {
    if (verify && T > 1) {
        mv(out_, xn_, E, vlogits_, V, T, st_);
        ck_cuda(
            cudaMemcpyAsync(logits_, vlogits_ + uint64_t(T - 1) * V, uint64_t(V) * 4, cudaMemcpyDeviceToDevice, st_),
            "logits");
    } else {
        mv(out_, xn_ + uint64_t(T - 1) * E, E, logits_, V, 1, st_);
    }
    argmax(logits_, V, next_, st_);
}

// one block of a decoding step on the GPU alone (no MoE): mixer and dense FFN
void Engine::plain_block(size_t bi) {
    const Block& b = blocks_[bi];
    const BlockW& w = bw_[bi];
    if (b.mixer != Mixer::None) {
        read_rms(R_, w.mix_read, w.mix_norm, xm_, gt_, st_);
        if (b.mixer == Mixer::Gdp)
            mixer_gdp(b, gt_);
        else
            mixer_attn(b, pos_, gt_);
        write(R_, um_, w.mix_write, w.mix_retain, gt_, st_);
    }
    if (b.dense) dense(b, gt_);
}

// decoding graph i: the MoE block before (its tail), the blocks between, and MoE block i up to its routing (the routed_
// event) and through its mixer; the last one ends with the output head. The first starts with the position and the
// embedding row (copied from pinned memory the host fills before each step).
void Engine::seg_pre(int i) {
    const int n = int(moe_blocks_.size());
    size_t from = 0;
    if (i == 0) {
        ck_cuda(cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, st_), "position");
        ck_cuda(cudaMemcpyAsync(emb_d_, emb_h_, uint64_t(gt_) * E * 2, cudaMemcpyHostToDevice, st_), "embed");
        embed(emb_d_, gt_, R_, st_);
    } else {
        moe_tail(blocks_[moe_blocks_[i - 1]], gt_, true);
        from = moe_blocks_[i - 1] + 1;
    }
    size_t to = i < n ? moe_blocks_[i] : blocks_.size();
    for (size_t bi = from; bi < to; ++bi) plain_block(bi);
    if (i < n) {
        const Block& b = blocks_[to];
        const BlockW& w = bw_[to];
        read_rms(R_, moe_[b.moe_i].sc_read, moe_[b.moe_i].sc_norm, rx_, gt_, st_);
        route_early(b, gt_);
        read_rms(R_, w.mix_read, w.mix_norm, xm_, gt_, st_);
        if (b.mixer == Mixer::Gdp)
            mixer_gdp(b, gt_);
        else
            mixer_attn(b, pos_, gt_);
        write(R_, um_, w.mix_write, w.mix_retain, gt_, st_);
    } else {
        // every token's hidden (the MTP block's cells, a verification's logits of each)
        read_rms(R_, readout_, final_norm_, xn_, gt_, st_);
        head(gt_, gt_ > 1);
    }
}

// decoding graph after MoE block i's routing: its experts in VRAM and its shared expert
void Engine::seg_post(int i) {
    const Block& b = blocks_[moe_blocks_[i]];
    read_rms(R_, bw_[moe_blocks_[i]].ffn_read, bw_[moe_blocks_[i]].ffn_norm, xn_, gt_, st_);
    experts_gpu(gt_, st_);
    shared_expert(moe_[b.moe_i], gt_);
}

void Engine::capture(std::vector<cudaGraphExec_t>& out, int n, void (Engine::*seg)(int)) {
    for (int i = 0; i < n; ++i) {
        cudaGraph_t g;
        ck_cuda(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "capture");
        capturing_ = true;
        (this->*seg)(i);
        capturing_ = false;
        ck_cuda(cudaStreamEndCapture(st_, &g), "capture");
        cudaGraphExec_t e;
        ck_cuda(cudaGraphInstantiate(&e, g, 0), "graph");
        cudaGraphDestroy(g);
        out.push_back(e);
    }
}

// T tokens (one, or a verification's) in captured graphs: two per MoE block around the host's expert decisions, and the
// last one; a set of graphs per T, captured when first needed
void Engine::decode_tokens(const int32_t* toks, int T) {
    for (int t = 0; t < T; ++t)
        if (toks[t] < 0 || toks[t] >= V) throw std::runtime_error("token id out of range");
    if (pos_ + T > kv_cap_) throw std::runtime_error("attention cache full");
    if (moe_blocks_.empty())
        for (size_t bi = 0; bi < blocks_.size(); ++bi)
            if (blocks_[bi].moe) moe_blocks_.push_back(bi);
    gt_ = T;
    auto& pre = pre_[T];
    auto& post = post_[T];
    if (pre.empty()) {
        capture(pre, int(moe_blocks_.size()) + 1, &Engine::seg_pre);
        capture(post, int(moe_blocks_.size()), &Engine::seg_post);
    }
    for (int t = 0; t < T; ++t) std::memcpy(emb_h_ + uint64_t(t) * E, emb_ + uint64_t(toks[t]) * E, E * 2);
    *pos_h_ = pos_;
    std::vector<cudaEvent_t> ev;
    auto mark = [&] {
        if (!o_.profile) return;
        cudaEvent_t e;
        ck_cuda(cudaEventCreate(&e), "event");
        ck_cuda(cudaEventRecord(e, st_), "event");
        ev.push_back(e);
    };
    for (size_t i = 0; i < moe_blocks_.size(); ++i) {
        const Block& b = blocks_[moe_blocks_[i]];
        mark();
        ck_cuda(cudaGraphLaunch(pre[i], st_), "graph");
        mark();
        double t0 = now_s();
        ck_cuda(cudaEventSynchronize(routed_), "route");
        stats_.t_route += now_s() - t0;
        for (int p = 0; p < T * K; ++p) ++uses_[b.moe_i * NE + ids_h_[p]], store_->hit(b.moe_i * NE + ids_h_[p]);
        moe_pairs(b.moe_i, T);
        mark();
        ck_cuda(cudaGraphLaunch(post[i], st_), "graph");
        mark();
        experts_cpu();
    }
    mark();
    ck_cuda(cudaGraphLaunch(pre.back(), st_), "graph");
    mark();
    if (drafting_) mtp_after(T);
    if (o_.profile) {
        ck_cuda(cudaStreamSynchronize(st_), "profile");
        // per MoE block: [pre start, pre end, post start, post end]; then the final graph
        for (size_t i = 0; i + 1 < ev.size(); i += 2) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev[i], ev[i + 1]);
            bool last = i + 2 == ev.size();
            (last || (i / 2) % 2 == 0 ? stats_.g_pre : stats_.g_post) += ms / 1e3;
            if (i + 2 < ev.size()) {
                cudaEventElapsedTime(&ms, ev[i + 1], ev[i + 2]);
                stats_.g_gap += ms / 1e3;
            }
        }
        for (auto e : ev) cudaEventDestroy(e);
    }
}

// a decoding step of gt_ tokens as one graph: the position, step number and embedding rows copied in; each MoE block's
// routes and latents go to the host right after its routing, and the GPU waits for the host's CPU experts only after
// its mixer, its own experts and its shared expert
void Engine::round_graph() {
    ck_cuda(cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, st_), "position");
    ck_cuda(cudaMemcpyAsync(seq_d_, seq_h_, 4, cudaMemcpyHostToDevice, st_), "step");
    ck_cuda(cudaMemcpyAsync(emb_d_, emb_h_, uint64_t(gt_) * E * 2, cudaMemcpyHostToDevice, st_), "embed");
    embed(emb_d_, gt_, R_, st_);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const Block& b = blocks_[bi];
        if (!b.moe) {
            plain_block(bi);
            continue;
        }
        const BlockW& w = bw_[bi];
        const MoeW& m = moe_[b.moe_i];
        read_rms(R_, m.sc_read, m.sc_norm, rx_, gt_, st_);
        proj(m.rx, rx_, E, rl_, RX, gt_);
        route(rl_, RX, m.bias, ids_, wts_, gt_, st_);
        lookup_pairs(ids_, table_d_ + uint64_t(b.moe_i) * NE, slots_d_, cpu_d_, nmiss_d_,
                     rids_h_ + uint64_t(b.moe_i) * VMAX * K, rl_ + NE, RX, lat_h_, bell_h_ + b.moe_i, seq_d_, gt_, st_);
        // the routed experts read the latents from before the mixer: on the side stream while the mixer runs
        ck_cuda(cudaEventRecord(fork_, st_), "fork");
        ck_cuda(cudaStreamWaitEvent(side_, fork_, 0), "fork");
        experts_gpu(gt_, side_);
        if (o_.gpu_ram > 0) {
            wait_host(rbell_h_ + b.moe_i, seq_d_, nmiss_d_, waited_h_ + 1, side_);
            experts_ram(rslots_h_ + uint64_t(b.moe_i) * VMAX * K, nmiss_d_, rl_ + NE, RX, h_, y_, cpu_d_, rlist_d_,
                        gt_ * K, side_);
        }
        ck_cuda(cudaEventRecord(join_, side_), "join");
        read_rms(R_, w.mix_read, w.mix_norm, xm_, gt_, st_);
        if (b.mixer == Mixer::Gdp)
            mixer_gdp(b, gt_);
        else
            mixer_attn(b, pos_, gt_);
        write(R_, um_, w.mix_write, w.mix_retain, gt_, st_);
        read_rms(R_, w.ffn_read, w.ffn_norm, xn_, gt_, st_);
        shared_expert(m, gt_);
        ck_cuda(cudaStreamWaitEvent(st_, join_, 0), "join");
        wait_host(done_h_ + b.moe_i, seq_d_, nmiss_d_, waited_h_, st_);
        moe_tail(b, gt_, true);
    }
    read_rms(R_, readout_, final_norm_, xn_, gt_, st_);
    head(gt_, gt_ > 1);
}

// T tokens (one, or a verification's) in one graph (captured when a T is first needed), the experts in VRAM those
// the store's table has now; the host answers each MoE block as its routes come, and the step's CPU experts are
// promoted after its last (the slots the step reads are this step's, which no promotion takes)
void Engine::decode_round(const int32_t* toks, int T) {
    for (int t = 0; t < T; ++t)
        if (toks[t] < 0 || toks[t] >= V) throw std::runtime_error("token id out of range");
    if (pos_ + T > kv_cap_) throw std::runtime_error("attention cache full");
    gt_ = T;
    if (!one_[T]) {
        cudaGraph_t g;
        ck_cuda(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "capture");
        capturing_ = true;
        round_graph();
        capturing_ = false;
        ck_cuda(cudaStreamEndCapture(st_, &g), "capture");
        ck_cuda(cudaGraphInstantiate(&one_[T], g, 0), "graph");
        cudaGraphDestroy(g);
    }
    for (int t = 0; t < T; ++t) std::memcpy(emb_h_ + uint64_t(t) * E, emb_ + uint64_t(toks[t]) * E, E * 2);
    *pos_h_ = pos_;
    *seq_h_ = ++seq_;
    store_->vram_table(table_h_);
    ck_cuda(cudaMemcpyAsync(table_d_, table_h_, uint64_t(nkeys_) * sizeof(void*), cudaMemcpyHostToDevice, st_),
            "expert table");
    store_->begin_step();
    promote_.clear();
    cudaEvent_t ev[2] = {};
    if (o_.profile)
        for (auto& e : ev) ck_cuda(cudaEventCreate(&e), "event");
    if (o_.profile) ck_cuda(cudaEventRecord(ev[0], st_), "event");
    ck_cuda(cudaGraphLaunch(one_[T], st_), "graph");
    if (o_.profile) ck_cuda(cudaEventRecord(ev[1], st_), "event");
    if (drafting_) mtp_after(T);
    const int n = int(moe_.size());
    int i = 0;
    try {
        for (; i < n; ++i) answer(i);
    } catch (...) {
        for (; i < n; ++i) {  // the GPU runs on to its end
            if (rbell_h_) {
                std::fill(rslots_h_ + uint64_t(i) * VMAX * K, rslots_h_ + uint64_t(i + 1) * VMAX * K, nullptr);
                std::atomic_thread_fence(std::memory_order_release);
                reinterpret_cast<volatile unsigned*>(rbell_h_)[i] = seq_;
            }
            reinterpret_cast<volatile unsigned*>(done_h_)[i] = seq_;
        }
        cudaStreamSynchronize(st_);
        throw;
    }
    for (int key : promote_) store_->promote(key);
    if (o_.profile) {
        float ms = 0;
        ck_cuda(cudaEventSynchronize(ev[1]), "profile");
        cudaEventElapsedTime(&ms, ev[0], ev[1]);
        stats_.g_pre += ms / 1e3;
        for (auto e : ev) cudaEventDestroy(e);
    }
}

// MoE block i of the step in flight: its routes from the GPU, the pairs whose experts the step's table lacks computed
// on the CPU (from RAM, read from the checkpoint first if needed), the answer given; then the routes counted
void Engine::answer(int i) {
    const double t0 = now_s();
    wait_bell(i);
    stats_.t_route += now_s() - t0;
    const int P = gt_ * K;
    const int* ids = rids_h_ + uint64_t(i) * VMAX * K;
    miss_.clear();
    for (int p = 0; p < P; ++p)
        if (!table_h_[i * NE + ids[p]]) miss_.push_back(p);
    if (!miss_.empty()) {
        cpu_jobs(i, ids);
        if (rbell_h_ && i < int(moe_.size())) give_gpu(i);
        experts_cpu();
        std::atomic_thread_fence(std::memory_order_release);
        reinterpret_cast<volatile unsigned*>(done_h_)[i] = seq_;
    }
    stats_.expert_uses += P;
    for (int p = 0; p < P; ++p) {
        const int key = i * NE + ids[p];
        ++uses_[key];
        store_->hit(key);
        if (table_h_[key])
            store_->vram(key);
        else
            promote_.push_back(key);
    }
}

// MoE block i's single-token jobs in RAM to the GPU while its estimated time stays under the CPU's for the jobs left;
// published even when it takes none: the GPU waits for them whenever the block has misses
void Engine::give_gpu(int i) {
    const uint8_t** row = rslots_h_ + uint64_t(i) * VMAX * K;
    std::fill(row, row + gt_ * K, nullptr);
    const int cpu_left = int(jobs_.size() + late_.size());
    int gpu = 0;
    size_t keep = 0;
    for (size_t j = 0; j < jobs_.size(); ++j) {
        const bool take = jobs_[j].n == 1 && gpu < RAM_MAX && (gpu + 1) * o_.gpu_ram <= (cpu_left - gpu - 1) * 100;
        if (take)
            row[jobs_pair_[j]] = jobs_[j].src[0], ++gpu;
        else
            jobs_[keep++] = jobs_[j];
    }
    jobs_.resize(keep);
    stats_.gpu_ram_experts += gpu;
    std::atomic_thread_fence(std::memory_order_release);
    reinterpret_cast<volatile unsigned*>(rbell_h_)[i] = seq_;
}

// until the GPU has rung MoE block i's bell for this step (a failed or finished stream that has not is an error)
void Engine::wait_bell(int i) {
    const volatile unsigned* b = bell_h_ + i;
    for (uint32_t n = 1; *b != seq_; ++n) {
        _mm_pause();
        if (n % 4096) continue;
        const cudaError_t e = cudaStreamQuery(st_);
        if (e == cudaErrorNotReady || *b == seq_) continue;
        ck_cuda(e, "decoding step");
        throw std::runtime_error("decoding step: the graph ended without MoE block " + std::to_string(i) + "'s routes");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

// once a second while no call runs: the RAM floor kept, and pinned RAM taken back after two idle seconds
void Engine::watch() {
    std::unique_lock<std::mutex> w(watch_mu_);
    while (!watch_cv_.wait_for(w, std::chrono::milliseconds(o_.watch_ms), [this] { return watch_stop_; })) {
        std::unique_lock<std::recursive_mutex> run(run_mu_, std::try_to_lock);
        if (!run.owns_lock()) continue;
        try {
            store_->keep_ram(o_.ram_keep_mib, now_s() - idle_since_ > 2.0);
            live_tick();
            if (now_s() - idle_since_ > o_.kv_idle_s) {
                int need = pos_;  // the checkpoints' positions too: a restore may go back to any of them
                for (const auto& s : snaps_) need = std::max(need, s.second.pos);
                kv_fit(need);
            }
        } catch (const std::exception& x) {
            std::fprintf(stderr, "m5: RAM floor: %s\n", x.what());
        }
    }
}

int Engine::feed(const int32_t* tokens, int n, float* logits) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    struct Idle {
        Engine& e;
        ~Idle() {
            e.idle_since_ = now_s();
            e.live_busy_ = false;
            e.live_left_ = 0;
        }
    } idle{*this};
    live_busy_ = true;
    if (n <= 0) throw std::runtime_error("feed: no tokens");
    // the system's RAM floor holds whatever else grows: pinned expert RAM given back when it does not (between calls
    // the watcher does it)
    double t = now_s();
    if (t - ram_checked_ > 1.0) store_->keep_ram(o_.ram_keep_mib, false), ram_checked_ = t;
    if (pos_ + n > o_.ctx) throw std::runtime_error("feed: context full");
    if (pos_ + n > kv_cap_) kv_fit(pos_ + n);
    for (auto it = snaps_.begin(); it != snaps_.end();) {
        auto next = std::next(it);
        if (it->second.pos > pos_) drop_snap(it);
        it = next;
    }
    hist_.resize(pos_);
    hist_.insert(hist_.end(), tokens, tokens + n);
    if (n <= o_.chunk) store_->tick(n);  // the experts' heat counts decoding-sized steps (a prompt streams through)
    if (o_.graphs && (n == 1 || (n == verifying_ && n <= VMAX))) {
        if (o_.one_graph)
            decode_round(tokens, n);
        else
            decode_tokens(tokens, n);
        pos_ += n;
        if (!verifying_) live_gen_ += n, live_since_ += n;  // a verification's tokens count once accepted
    } else if (n <= o_.small_prompt) {
        live_since_ = 0;
        const PromptReads reading(*store_);
        for (int i = 0; i < n; i += o_.chunk) {
            const int T = n - i < o_.chunk ? n - i : o_.chunk;
            live_left_ = n - i;
            forward(tokens + i, T);
            pos_ += T;
        }
        live_read_ += n;
    } else {
        live_since_ = 0;
        const PromptReads reading(*store_);
        if (n > o_.chunk && store_->lent()) {  // a span streams experts through the bank: its slots come back
            store_->wait(st_);
            ck_cuda(cudaStreamSynchronize(st_), "bank");
            store_->lend(false);
        }
        span_fit(std::min(n, o_.span));  // a span's rows mapped (the room from the expert pool), given back after
        for (int i = 0; i < n; i += o_.span) {
            int T = n - i < o_.span ? n - i : o_.span;
            live_left_ = n - i;
            forward(tokens + i, T);
            pos_ += T;
        }
        if (!span_hold_) span_fit(o_.chunk);
        live_read_ += n;
        if (!store_->lent()) {  // decoding next: the bank's slots serve as resident slots again
            store_->wait(st_);
            ck_cuda(cudaStreamSynchronize(st_), "bank");
            store_->lend(true);
        }
    }
    live_tick();
    int next = 0;
    ck_cuda(cudaMemcpyAsync(&next, next_, 4, cudaMemcpyDeviceToHost, st_), "next");
    if (logits) ck_cuda(cudaMemcpyAsync(logits, logits_, uint64_t(V) * 4, cudaMemcpyDeviceToHost, st_), "logits");
    ck_cuda(cudaStreamSynchronize(st_), "feed");
    return next;
}

// the console's live document (live.hpp): what runs, the tokens read and decoded, where the experts are and how
// often each is routed to; written at most twice a second
void Engine::live_tick() {
    const double now = now_s();
    if (!live_ || !live_->due(now)) return;
    LiveState s;
    std::string dir = o_.dir;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    s.model = dir.substr(dir.find_last_of('/') + 1);  // the checkpoint's folder
    s.max_ctx = o_.ctx;
    s.pos = pos_;
    s.reading = live_left_;
    s.busy = live_busy_ || now - idle_since_ < 2.0;
    s.uptime_s = now - live_t0_;
    s.read = live_read_;
    s.generated = live_gen_;
    s.since_prompt = live_since_;
    s.uses = uses_;
    s.tiers.resize(uses_.size());
    store_->tiers(s.tiers.data(), int(s.tiers.size()));
    s.expert_bytes = SLOT;
    const StoreStats& st = store_->stats();
    s.lookups[0] = st.vram_hits;
    s.lookups[1] = st.ram_hits + st.bank_ram;
    s.lookups[2] = st.disk_reads;
    live_->write(s, now);
}

}  // namespace m5
