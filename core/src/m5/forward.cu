// forward.cu - one forward pass over up to a span of tokens, block by block: each mixer in chunks (its recurrent state
// and attention cells carry from chunk to chunk), each MoE over the whole span (a few tokens: an expert matvec per
// routed pair; more: the pairs grouped by expert, each expert read once).
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <vector>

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

void Engine::proj(const Mat& m, const float* x, int xs, float* y, int ys, int T) {
    if (T <= o_.mv_max) return mv(m, x, xs, y, ys, T, st_);
    split_bf16(x, xs, xb_, m.cols, T, st_);
    const WFmt f = m.fmt == Fmt::BF16 ? WFmt::BF16 : m.fmt == Fmt::FP8 ? WFmt::FP8 : WFmt::Q8;
    gemm(GemmW{f, m.rows, m.cols, m.w, m.s, m.f}, xb_, m.cols, T, y, ys, st_);
}

std::pair<double, std::string> Engine::check_proj(int T) {
    std::vector<std::pair<const Mat*, std::string>> mats;
    for (size_t i = 0; i < gdp_.size(); ++i) {
        mats.push_back({&gdp_[i].proj, "gdp proj " + std::to_string(i)});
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
    proj(g.proj, xm_, E, proj_, GPROJ, T);
    gdp_conv(proj_, gdp_hist_ + uint64_t(b.gdp) * 3 * GCONV, g.conv, conv_, T, st_);
    gdp_step(conv_, proj_, g.a_log, g.dt_bias, gdp_S_ + uint64_t(b.gdp) * GH * GK * GV, ao_, T, st_);
    gdp_gate_norm(ao_, proj_, g.o_norm, og_, T, st_);
    proj(g.wo, og_, GO, um_, E, T);
}

void Engine::mixer_attn(const Block& b, int pos, int T) {
    const AttnW& a = attn_[b.attn];
    const AttnCache& c = cache_[b.attn];
    proj(a.x8, xm_, E, ax_, AXR, T);
    proj(a.xb, xm_, E, ax_ + AQ + AKV, AXR, T);
    layernorm(xm_, E, a.qn_w, a.qn_b, xq_, E, E, T, IEPS, st_);
    proj(a.qb, xq_, E, qi_, IH * ID, T);
    index_query(qi_, ax_, wi_, T, st_);
    attn_store(ax_, a.kn_w, a.kn_b, c, pos, T, st_);
    for (int s0 = 0; s0 < T; s0 += SCORE_Q) {
        int n = T - s0 < SCORE_Q ? T - s0 : SCORE_Q;
        if (pos + s0 + n <= TOPK) continue;
        index_scores(qi_ + uint64_t(s0) * IH * ID, wi_ + s0 * IH, c, pos + s0, n, scores_, o_.ctx, st_);
        topk(scores_, o_.ctx, pos + s0, n, sel_ + uint64_t(s0) * TOPK, st_);
    }
    attn(ax_, c, sel_, pos, T, ao_, st_);
    proj(a.wo, ao_, AQ, um_, E, T);
}

// a decode-sized step's routing, from the residual before the mixer: on the host side while the mixer runs
void Engine::route_early(const Block& b, int T) {
    const MoeW& m = moe_[b.moe_i];
    proj(m.rx, rx_, E, rl_, RX, T);
    route(rl_, RX, m.bias, ids_, wts_, T, st_);
    ck_cuda(cudaMemcpyAsync(ids_h_, ids_, uint64_t(T) * K * 4, cudaMemcpyDeviceToHost, st_), "ids");
    ck_cuda(cudaMemcpy2DAsync(lat_h_, LAT * 4, rl_ + NE, RX * 4, LAT * 4, T, cudaMemcpyDeviceToHost, st_), "latents");
    ck_cuda(cudaEventRecord(routed_, st_), "event");
}

// a few tokens: the routed pairs whose experts are in VRAM an expert matvec each on the GPU, the others on the CPU
// from RAM (read from the checkpoint first when they are not there), each then promoted to VRAM in the background
void Engine::moe_pairs(const Block& b, int T) {
    const int P = T * K;
    store_->begin_step();
    jobs_.clear();
    miss_.clear();
    for (int p = 0; p < P; ++p) {
        slots_h_[p] = store_->vram(b.moe_i * NE + ids_h_[p]);
        if (!slots_h_[p]) miss_.push_back(p);
    }
    store_->fence(st_);
    for (int p : miss_) store_->prefetch_ram(b.moe_i * NE + ids_h_[p]);
    for (int p : miss_) store_->promote(b.moe_i * NE + ids_h_[p]);
    double t0 = now_s();
    for (int p : miss_) {
        const uint8_t* r = store_->ram(b.moe_i * NE + ids_h_[p]);
        jobs_.push_back({{r, r + W1B, r + W1B + S1B, r + W1B + S1B + W2B},
                         lat_h_ + uint64_t(p / K) * LAT,
                         ycpu_h_ + jobs_.size() * LAT});
    }
    stats_.t_ram += now_s() - t0;
    stats_.expert_uses += P;
    stats_.cpu_experts += miss_.size();
    ck_cuda(cudaMemcpyAsync(slots_d_, slots_h_, P * sizeof(void*), cudaMemcpyHostToDevice, st_), "slots");
    expert_up(slots_d_, rl_ + NE, RX, h_, P, st_);
    expert_down(slots_d_, h_, y_, P, st_);
}

// many tokens: the pairs grouped by expert, each expert loaded once and multiplied with all of its tokens
void Engine::moe_grouped(const Block& b, int T) {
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
    struct Batch {
        int base, tile0, ntiles;
    };
    std::vector<Batch> batches;
    int nt = 0;
    for (int e = 0; e < NE; ++e) {
        if (count[e] == 0) continue;
        const uint8_t* w = store_->vram(b.moe_i * NE + e);
        if (!w) w = store_->bank(b.moe_i * NE + e);
        if (batches.empty() || start[e + 1] - batches.back().base > PMAX) batches.push_back({start[e], nt, 0});
        Batch& bt = batches.back();
        for (int t0 = start[e]; t0 < start[e + 1]; t0 += 64) {
            tiles_h_[nt++] = {w, t0 - bt.base, (t0 + 64 < start[e + 1] ? t0 + 64 : start[e + 1]) - bt.base};
            ++bt.ntiles;
        }
    }
    store_->wait(st_);
    ck_cuda(cudaMemcpyAsync(tok_d_, tok_h_, P * 4, cudaMemcpyHostToDevice, st_), "order");
    ck_cuda(cudaMemcpyAsync(pair_d_, pair_h_, P * 4, cudaMemcpyHostToDevice, st_), "order");
    ck_cuda(cudaMemcpyAsync(tiles_d_, tiles_h_, nt * sizeof(GemmTile), cudaMemcpyHostToDevice, st_), "tiles");
    split_bf16(rl_ + NE, RX, latb_, LAT, T, st_);
    const uint64_t hplane = uint64_t(PMAX) * FE;
    for (const Batch& bt : batches) {
        gemm_experts_up(latb_, T, tok_d_ + bt.base, tiles_d_ + bt.tile0, bt.ntiles, hb_, hplane, st_);
        gemm_experts_down(hb_, hplane, pair_d_ + bt.base, tiles_d_ + bt.tile0, bt.ntiles, y_, st_);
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
    } else {
        proj(m.rx, rx_, E, rl_, RX, T);
        route(rl_, RX, m.bias, ids_, wts_, T, st_);
        ck_cuda(cudaMemcpyAsync(ids_h_, ids_, uint64_t(T) * K * 4, cudaMemcpyDeviceToHost, st_), "ids");
        ck_cuda(cudaStreamSynchronize(st_), "route");
    }
    // decoding's routing is what places the experts in the tiers (a prompt streams through the bank)
    if (small)
        for (int p = 0; p < T * K; ++p) ++uses_[b.moe_i * NE + ids_h_[p]];
    if (small)
        moe_pairs(b, T);
    else
        moe_grouped(b, T);
    // the shared expert on the GPU while the CPU computes the routed experts that are not in VRAM
    proj(m.sh1, xn_, E, sh_, SH, T);
    sqrelu(sh_, SH, SH, T, st_);
    proj(m.sh2, sh_, SH, u2_, E, T);
    if (small) {
        double t0 = now_s();
        cpu_->run(jobs_);
        stats_.t_cpu += now_s() - t0;
        for (size_t j = 0; j < miss_.size(); ++j)
            ck_cuda(
                cudaMemcpyAsync(y_ + uint64_t(miss_[j]) * LAT, ycpu_h_ + j * LAT, LAT * 4, cudaMemcpyHostToDevice, st_),
                "cpu experts");
    }
    moe_sum(y_, wts_, acc_, T, st_);
    rms(acc_, LAT, m.lat_norm, accn_, LAT, LAT, 1, T, EPS, st_);
    proj(m.up, accn_, LAT, u_, E, T);
    add(u_, E, u2_, E, E, T, st_);
    write(R_, u_, w.ffn_write, w.ffn_retain, T, st_);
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
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= V) throw std::runtime_error("token id out of range");
        std::memcpy(emb_h_ + uint64_t(t) * E, emb_ + uint64_t(tokens[t]) * E, E * 2);
    }
    ck_cuda(cudaMemcpyAsync(emb_d_, emb_h_, uint64_t(T) * E * 2, cudaMemcpyHostToDevice, st_), "embed");
    embed(emb_d_, T, R_, st_);
    if (jit_) add(R_, E, jit_, 0, E, T * WR, st_);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const Block& b = blocks_[bi];
        const BlockW& w = bw_[bi];
        if (b.mixer != Mixer::None) {
            // the routed experts read the residual from before the mixer
            if (b.moe) read_rms(R_, moe_[b.moe_i].sc_read, moe_[b.moe_i].sc_norm, rx_, T, st_);
            if (b.moe && T <= o_.chunk) route_early(b, T);
            for (int c0 = 0; c0 < T; c0 += o_.mix) {
                int n = T - c0 < o_.mix ? T - c0 : o_.mix;
                float* R = R_ + uint64_t(c0) * WR * E;
                read_rms(R, w.mix_read, w.mix_norm, xm_, n, st_);
                if (b.mixer == Mixer::Gdp)
                    mixer_gdp(b, n);
                else
                    mixer_attn(b, pos_ + c0, n);
                write(R, um_, w.mix_write, w.mix_retain, n, st_);
            }
        }
        if (b.moe) moe(b, T);
        if (b.dense) dense(b, T);
    }
    read_rms(R_ + uint64_t(T - 1) * WR * E, readout_, final_norm_, xn_, 1, st_);
    mv(out_, xn_, E, logits_, V, 1, st_);
    argmax(logits_, V, next_, st_);
}

int Engine::feed(const int32_t* tokens, int n, float* logits) {
    if (n <= 0) throw std::runtime_error("feed: no tokens");
    // the system's RAM floor holds whatever else grows: pinned expert RAM given back when it does not
    double t = now_s();
    if (t - ram_checked_ > 1.0) store_->keep_ram(o_.ram_keep_mib), ram_checked_ = t;
    if (pos_ + n > o_.ctx) throw std::runtime_error("feed: context full");
    for (auto it = snaps_.begin(); it != snaps_.end();) {
        auto next = std::next(it);
        if (it->second.pos > pos_) drop_snap(it);
        it = next;
    }
    for (int i = 0; i < n; i += o_.span) {
        int T = n - i < o_.span ? n - i : o_.span;
        forward(tokens + i, T);
        pos_ += T;
    }
    int next = 0;
    ck_cuda(cudaMemcpyAsync(&next, next_, 4, cudaMemcpyDeviceToHost, st_), "next");
    if (logits) ck_cuda(cudaMemcpyAsync(logits, logits_, uint64_t(V) * 4, cudaMemcpyDeviceToHost, st_), "logits");
    ck_cuda(cudaStreamSynchronize(st_), "feed");
    return next;
}

}  // namespace m5
