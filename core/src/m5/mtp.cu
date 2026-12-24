#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "engine.hpp"

namespace m5 {

using namespace geo;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void Engine::mtp_in(const uint16_t* emb, const float* h, int hs, int n) {
    bf16_to_f32(emb, mtp_e_, uint64_t(n) * E, st_);
    rms(mtp_e_, E, mtp_.norm_e, mtp_pair_, 2 * E, E, 1, n, EPS, st_);
    rms(h, hs, mtp_.norm_h, mtp_pair_ + E, 2 * E, E, 1, n, EPS, st_);
    proj(mtp_.lin, mtp_pair_, 2 * E, mtp_u_, E, n);
}

// cell row p holds the hidden at p with the token at p + 1
void Engine::mtp_rows(const uint16_t* emb, const float* h, int hs, int pos, int n) {
    for (int c0 = 0; c0 < n; c0 += o_.mix) {
        const int k = std::min(o_.mix, n - c0);
        mtp_in(emb + uint64_t(c0) * E, h + uint64_t(c0) * hs, hs, k);
        rms(mtp_u_, E, mtp_.attn_norm, xm_, E, E, 1, k, EPS, st_);
        attn_layer(mtp_.a, mtp_cache_, pos + c0, k, false);
    }
}

void Engine::mtp_draft(const uint16_t* emb, const float* h, int pos, float* h_out, float* logits) {
    const MoeW& m = mtp_.m;
    mtp_in(emb, h, E, 1);
    rms(mtp_u_, E, mtp_.attn_norm, xm_, E, E, 1, 1, EPS, st_);
    attn_layer(mtp_.a, mtp_cache_, pos, 1, true);
    add(um_, E, mtp_u_, E, E, 1, st_);
    rms(mtp_u_, E, m.sc_norm, rx_, E, E, 1, 1, EPS, st_);
    proj(m.rx, rx_, E, rl_, RX, 1);
    route(rl_, RX, m.bias, ids_, wts_, 1, st_);
    if (o_.draft_card) {
        card_pairs(ids_, card_table_d_, slots_d_, cpu_d_, wts_, K, st_);
        ck(cudaMemcpyAsync(card_ids_h_ + card_pending_ * K, ids_, K * 4, cudaMemcpyDeviceToHost, st_), "ids");
        ++card_pending_;
        experts_gpu(1, st_);
        rms(um_, E, mtp_.ffn_norm, xn_, E, E, 1, 1, EPS, st_);
        shared_expert(m, 1);
        moe_sum(y_, cpu_d_, ycpu_h_, wts_, acc_, 1, st_);
        rms(acc_, LAT, m.lat_norm, accn_, LAT, LAT, 1, 1, EPS, st_);
        proj(m.up, accn_, LAT, u_, E, 1);
        add(u_, E, u2_, E, E, 1, st_);
        add(u_, E, um_, E, E, 1, st_);
        rms(u_, E, mtp_.norm, h_out, E, E, 1, 1, EPS, st_);
        mv(draft_head_, h_out, E, logits, V, 1, st_);
        return;
    }
    ck(cudaMemcpyAsync(ids_h_, ids_, K * 4, cudaMemcpyDeviceToHost, st_), "ids");
    ck(cudaMemcpyAsync(lat_h_, rl_ + NE, LAT * 4, cudaMemcpyDeviceToHost, st_), "latents");
    ck(cudaStreamSynchronize(st_), "route");
    const int layer = int(moe_.size());
    for (int p = 0; p < K; ++p) ++uses_[layer * NE + ids_h_[p]], store_->hit(layer * NE + ids_h_[p]);
    moe_pairs(layer, 1);
    experts_gpu(1, st_);
    rms(um_, E, mtp_.ffn_norm, xn_, E, E, 1, 1, EPS, st_);
    shared_expert(m, 1);
    experts_cpu(true);
    moe_sum(y_, cpu_d_, ycpu_h_, wts_, acc_, 1, st_);
    rms(acc_, LAT, m.lat_norm, accn_, LAT, LAT, 1, 1, EPS, st_);
    proj(m.up, accn_, LAT, u_, E, 1);
    add(u_, E, u2_, E, E, 1, st_);
    add(u_, E, um_, E, E, 1, st_);
    rms(u_, E, mtp_.norm, h_out, E, E, 1, 1, EPS, st_);
    mv(draft_head_, h_out, E, logits, V, 1, st_);
}

void Engine::mtp_after(int T) {
    if (mtp_wait_ == pos_ - 1) mtp_rows(emb_d_, mtp_h_, E, pos_ - 1, 1);
    if (T > 1) mtp_rows(emb_d_ + E, xn_, E, pos_, T - 1);
    ck(cudaMemcpyAsync(mtp_h_, xn_ + uint64_t(T - 1) * E, E * 4, cudaMemcpyDeviceToDevice, st_), "mtp hidden");
    mtp_wait_ = pos_ + T - 1;
}

void Engine::refresh_card_table() {
    const int layer = int(moe_.size());
    store_->begin_step();
    for (int i = 0; i < card_pending_ * K; ++i) {
        const int key = layer * NE + card_ids_h_[i];
        ++uses_[key];
        store_->hit(key);
        if (!card_table_h_[card_ids_h_[i]]) store_->promote(key);
    }
    card_pending_ = 0;
    for (int e = 0; e < NE; ++e) card_table_h_[e] = store_->vram_kept(layer * NE + e);
    ck(cudaMemcpyAsync(card_table_d_, card_table_h_, uint64_t(NE) * sizeof(void*), cudaMemcpyHostToDevice, st_),
       "card table");
}

void Engine::draft_top_n(bool listed) {
    if (!o_.draft_sample) return;
    if (listed)
        top_n_listed(mtp_logits_, dv_n_d_, dv_ids_d_, vcand_v_, vcand_i_, dtop_v_, dtop_i_, st_);
    else
        top_n(mtp_logits_, 1, vcand_v_, vcand_i_, dtop_v_, dtop_i_, st_);
    ck(cudaMemcpyAsync(dtop_hv_, dtop_v_, TOP_N * 4, cudaMemcpyDeviceToHost, st_), "draft top");
    ck(cudaMemcpyAsync(dtop_hi_, dtop_i_, TOP_N * 4, cudaMemcpyDeviceToHost, st_), "draft top");
}

void Engine::draft_top(float* v, int32_t* ids) const {
    if (!o_.draft_sample) throw std::runtime_error("draft_top: the engine was opened without draft_sample");
    std::memcpy(v, dtop_hv_, TOP_N * 4);
    std::memcpy(ids, dtop_hi_, TOP_N * 4);
}

int Engine::draft(int32_t tok, int step, float* p) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    if (!drafting_ || mtp_wait_ != pos_ - 1 || step < 0 || step + 1 >= VMAX)
        throw std::runtime_error("draft: no draft to make here (drafting off, or no hidden waiting)");
    if (tok < 0 || tok >= V) throw std::runtime_error("draft: token id out of range");
    // drafts write the MTP cache at pos_ - 1 + step, ahead of the verification feed that grows the caches
    if (pos_ + VMAX > kv_cap_ && kv_cap_ < o_.ctx) kv_fit(std::min(o_.ctx, pos_ + VMAX));
    if (pos_ + step > kv_cap_) throw std::runtime_error("draft: context full");
    if (o_.one_graph && !o_.draft_card) {
        std::memcpy(emb_h_, emb_ + uint64_t(tok) * E, E * 2);
        return draft_one_graph(step, p);
    }
    if (o_.draft_card && step == 0) refresh_card_table();
    std::memcpy(emb_h_, emb_ + uint64_t(tok) * E, E * 2);
    ck(cudaMemcpyAsync(emb_d_, emb_h_, E * 2, cudaMemcpyHostToDevice, st_), "embed");
    mtp_draft(emb_d_, step == 0 ? mtp_h_ : mtp_o_, pos_ - 1 + step, mtp_o_, mtp_logits_);
    top_prob(mtp_logits_, V, next_, next_p_, st_);
    draft_top_n(false);
    int top = -1;
    float prob = 0.f;
    ck(cudaMemcpyAsync(&top, next_, 4, cudaMemcpyDeviceToHost, st_), "draft");
    ck(cudaMemcpyAsync(&prob, next_p_, 4, cudaMemcpyDeviceToHost, st_), "draft");
    ck(cudaStreamSynchronize(st_), "draft");
    if (p) *p = prob;
    return top;
}

// the table and the draft experts' promotions change only at a round's first draft, when nothing is in flight
void Engine::draft_graph(int from_draft) {
    const MoeW& m = mtp_.m;
    const int L = int(moe_.size());
    ck(cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, st_), "position");
    ck(cudaMemcpyAsync(seq_d_, seq_h_, 4, cudaMemcpyHostToDevice, st_), "step");
    ck(cudaMemcpyAsync(emb_d_, emb_h_, E * 2, cudaMemcpyHostToDevice, st_), "embed");
    mtp_in(emb_d_, from_draft ? mtp_o_ : mtp_h_, E, 1);
    rms(mtp_u_, E, mtp_.attn_norm, xm_, E, E, 1, 1, EPS, st_);
    attn_layer(mtp_.a, mtp_cache_, 0, 1, true);
    add(um_, E, mtp_u_, E, E, 1, st_);
    rms(mtp_u_, E, m.sc_norm, rx_, E, E, 1, 1, EPS, st_);
    proj(m.rx, rx_, E, rl_, RX, 1);
    route(rl_, RX, m.bias, ids_, wts_, 1, st_);
    lookup_pairs(ids_, table_d_ + uint64_t(L) * NE, slots_d_, cpu_d_, nmiss_d_, rids_h_ + uint64_t(L) * VMAX * K,
                 rl_ + NE, RX, lat_h_, bell_h_ + L, seq_d_, 1, st_);
    experts_gpu(1, st_);
    rms(um_, E, mtp_.ffn_norm, xn_, E, E, 1, 1, EPS, st_);
    shared_expert(m, 1);
    wait_host(done_h_ + L, seq_d_, nmiss_d_, waited_h_, st_);
    moe_sum(y_, cpu_d_, ycpu_h_, wts_, acc_, 1, st_);
    rms(acc_, LAT, m.lat_norm, accn_, LAT, LAT, 1, 1, EPS, st_);
    proj(m.up, accn_, LAT, u_, E, 1);
    add(u_, E, u2_, E, E, 1, st_);
    add(u_, E, um_, E, E, 1, st_);
    rms(u_, E, mtp_.norm, mtp_o_, E, E, 1, 1, EPS, st_);
    if (dv_n_d_) {
        mv_rows(draft_head_, dv_ids_d_, dv_n_d_, DV_CAP, mtp_o_, mtp_logits_, st_);
        top_prob_listed(mtp_logits_, dv_n_d_, dv_ids_d_, next_, next_p_, st_);
    } else {
        mv(draft_head_, mtp_o_, E, mtp_logits_, V, 1, st_);
        top_prob(mtp_logits_, V, next_, next_p_, st_);
    }
    draft_top_n(dv_n_d_ != nullptr);
    ck(cudaMemcpyAsync(drafted_h_, next_, 4, cudaMemcpyDeviceToHost, st_), "draft");
    ck(cudaMemcpyAsync(drafted_h_ + 1, next_p_, 4, cudaMemcpyDeviceToHost, st_), "draft");
}

int Engine::draft_one_graph(int step, float* p) {
    const int L = int(moe_.size()), w = step > 0;
    if (step == 0) {
        if (dv_n_d_) sync_draft_vocab();
        store_->begin_step();
        for (int key : mtp_promote_) store_->promote(key);
        mtp_promote_.clear();
        store_->vram_table(table_h_);
        ck(cudaMemcpyAsync(table_d_, table_h_, uint64_t(nkeys_) * sizeof(void*), cudaMemcpyHostToDevice, st_),
           "expert table");
    }
    gt_ = 1;
    if (!dgraph_[w]) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "capture");
        capturing_ = true;
        draft_graph(w);
        capturing_ = false;
        ck(cudaStreamEndCapture(st_, &g), "capture");
        ck(cudaGraphInstantiate(&dgraph_[w], g, 0), "graph");
        cudaGraphDestroy(g);
    }
    *pos_h_ = pos_ - 1 + step;
    *seq_h_ = ++seq_;
    ck(cudaGraphLaunch(dgraph_[w], st_), "graph");
    try {
        answer(L);
    } catch (...) {
        reinterpret_cast<volatile unsigned*>(done_h_)[L] = seq_;
        cudaStreamSynchronize(st_);
        throw;
    }
    mtp_promote_.insert(mtp_promote_.end(), promote_.begin(), promote_.end());
    promote_.clear();
    ck(cudaStreamSynchronize(st_), "draft");
    if (p) std::memcpy(p, drafted_h_ + 1, 4);
    return drafted_h_[0];
}

void Engine::verify_pass(const int32_t* tokens, int T) {
    if (!drafting_ || T < 2 || T > VMAX) throw std::runtime_error("verify: 2 to VMAX tokens, with drafting on");
    verifying_ = T;
    try {
        feed(tokens, T);
    } catch (...) {
        verifying_ = 0;
        throw;
    }
    verifying_ = 0;
}

void Engine::verify(const int32_t* tokens, int T, float* logits) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    verify_pass(tokens, T);
    vread_ = T;
    verified_logits(logits);
}

void Engine::verified_logits(float* logits) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    if (vread_ < 2) throw std::runtime_error("verified_logits: right after a verification");
    if (o_.rough_head) mv(out_, xn_, E, vlogits_, V, vread_, st_);
    ck(cudaMemcpyAsync(logits, vlogits_, uint64_t(vread_) * V * 4, cudaMemcpyDeviceToHost, st_), "logits");
    ck(cudaStreamSynchronize(st_), "verify");
}

void Engine::verify_top(const int32_t* tokens, int T, float* top_v, int32_t* top_i) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    verify_pass(tokens, T);
    const auto read = [&] {
        ck(cudaMemcpyAsync(top_v, vtop_v_, uint64_t(T) * TOP_N * 4, cudaMemcpyDeviceToHost, st_), "top logits");
        ck(cudaMemcpyAsync(top_i, vtop_i_, uint64_t(T) * TOP_N * 4, cudaMemcpyDeviceToHost, st_), "top logits");
        ck(cudaStreamSynchronize(st_), "verify");
    };
    if (o_.rough_head) {
        ck(cudaMemcpyAsync(rough_count_h_, rough_.count, uint64_t(T) * 4, cudaMemcpyDeviceToHost, st_), "candidates");
        read();
        const int most = *std::max_element(rough_count_h_, rough_count_h_ + T);
        stats_.rough_rows = std::max(stats_.rough_rows, most);
        if (most <= ROUGH_CAP) {
            vread_ = T;
            return;
        }
        ++stats_.rough_full;
        mv(out_, xn_, E, vlogits_, V, T, st_);
    }
    top_n(vlogits_, T, vcand_v_, vcand_i_, vtop_v_, vtop_i_, st_);
    read();
    vread_ = T;
}

void Engine::accept(int k) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    const int T = vread_;
    if (T < 2 || k < 1 || k > T) throw std::runtime_error("accept: 1 to T tokens of the last verification");
    vread_ = 0;
    live_gen_ += k;
    live_since_ += k;
    if (k == T) return;
    const uint64_t ns = uint64_t(GH) * GK * GV, nh = 3ull * GCONV;
    for (size_t l = 0; l < gdp_.size(); ++l) {
        ck(cudaMemcpyAsync(gdp_S_ + l * ns, vsnap_S_ + (l * (VMAX - 1) + k - 1) * ns, ns * 4, cudaMemcpyDeviceToDevice,
                           st_),
           "accept");
        ck(cudaMemcpyAsync(gdp_hist_ + l * nh, vsnap_h_ + (l * (VMAX - 1) + k - 1) * nh, nh * 4,
                           cudaMemcpyDeviceToDevice, st_),
           "accept");
    }
    pos_ -= T - k;
    hist_.resize(pos_);
    ck(cudaMemcpyAsync(mtp_h_, xn_ + uint64_t(k - 1) * E, E * 4, cudaMemcpyDeviceToDevice, st_), "mtp hidden");
    mtp_wait_ = pos_ - 1;
    ck(cudaStreamSynchronize(st_), "accept");
}

void Engine::last_rows(int T, float* hidden, int32_t* picks, float* top_v, int32_t* top_i) {
    if (!drafting_ || T < 1 || T > span_rows_)
        throw std::runtime_error("last_rows: a feed of 1 to span tokens, drafting on, its rows held (hold_span)");
    ck(cudaMemcpyAsync(hidden, xn_, uint64_t(T) * E * 4, cudaMemcpyDeviceToHost, st_), "hidden rows");
    for (int t = 0; t < T; t += VMAX) {
        const int n = std::min(VMAX, T - t);
        mv(out_, xn_ + uint64_t(t) * E, E, vlogits_, V, n, st_);
        for (int i = 0; i < n; ++i) {
            argmax(vlogits_ + uint64_t(i) * V, V, next_, st_);
            ck(cudaMemcpyAsync(picks + t + i, next_, 4, cudaMemcpyDeviceToHost, st_), "pick");
        }
        if (!top_v) continue;
        top_n(vlogits_, n, vcand_v_, vcand_i_, vtop_v_, vtop_i_, st_);
        ck(cudaMemcpyAsync(top_v + uint64_t(t) * TOP_N, vtop_v_, uint64_t(n) * TOP_N * 4, cudaMemcpyDeviceToHost, st_),
           "top logits");
        ck(cudaMemcpyAsync(top_i + uint64_t(t) * TOP_N, vtop_i_, uint64_t(n) * TOP_N * 4, cudaMemcpyDeviceToHost, st_),
           "top logits");
    }
    ck(cudaStreamSynchronize(st_), "last rows");
}

double Engine::mtp_agreement(const int32_t* tokens, int n, int from) {
    if (!o_.mtp) throw std::runtime_error("mtp_agreement: the MTP block is not loaded");
    if (n > o_.span || from < 0 || from + 2 >= n) throw std::runtime_error("mtp_agreement: from < n - 2, n <= span");
    reset();
    drafting_ = true;
    const bool held = span_hold_;
    span_hold_ = true;
    feed(tokens, n);
    // the prompt's hiddens from `from` on, kept apart from xn_ (a draft uses it)
    float* hid = nullptr;
    ck(cudaMalloc(&hid, uint64_t(n - from) * E * 4), "cudaMalloc");
    ck(cudaMemcpyAsync(hid, xn_ + uint64_t(from) * E, uint64_t(n - from) * E * 4, cudaMemcpyDeviceToDevice, st_),
       "hid");
    ck(cudaStreamSynchronize(st_), "hid");
    span_hold_ = held;
    if (!held) span_fit(o_.chunk);
    int same = 0;
    for (int p = from; p + 2 < n; ++p) {
        std::memcpy(emb_h_, emb_ + uint64_t(tokens[p + 1]) * E, E * 2);
        ck(cudaMemcpyAsync(emb_d_, emb_h_, E * 2, cudaMemcpyHostToDevice, st_), "embed");
        mtp_draft(emb_d_, hid + uint64_t(p - from) * E, p, mtp_o_, mtp_logits_);
        argmax(mtp_logits_, V, next_, st_);
        int top = -1;
        ck(cudaMemcpyAsync(&top, next_, 4, cudaMemcpyDeviceToHost, st_), "draft");
        ck(cudaStreamSynchronize(st_), "draft");
        same += top == tokens[p + 2];
    }
    cudaFree(hid);
    drafting_ = false;
    return double(same) / (n - 2 - from);
}

}  // namespace m5
