#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "c12.cuh"
#include "engine.hpp"
#include "experts.hpp"
#include "json.hpp"

namespace m5 {

using namespace geo;

namespace {

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void expect(const Json& j, const char* key, double v) {
    double x = j.at(key).num;
    if (x != v && std::fabs(x - v) > 1e-6 * std::fabs(v))
        throw std::runtime_error(std::string("params.json: unexpected ") + key);
}

void check_params(const Json& p) {
    expect(p, "dim", E);
    expect(p, "n_layers", SUB);
    expect(p, "n_heads", AH);
    expect(p, "n_kv_heads", 1);
    expect(p, "head_dim", AD);
    expect(p, "vocab_size", V);
    expect(p, "hidden_dim", FD);
    expect(p, "norm_eps", EPS);
    expect(p, "squared_relu_tanh_clamp_scale", CLAMP);
    const Json& g = p.at("gdp");
    expect(g, "n_qk_heads", GH);
    expect(g, "n_v_heads", GH);
    expect(g, "qk_head_dim", GK);
    expect(g, "v_head_dim", GV);
    expect(g, "conv_kernel_size", CK);
    expect(g, "num_householder", NHH);
    if (g.at("decay").at("lower_bound").kind != Json::Null) throw std::runtime_error("params.json: GDP decay bound");
    const Json& m = p.at("moe");
    expect(m, "num_experts", NE);
    expect(m, "num_experts_per_tok", K);
    expect(m, "expert_hidden_dim", FE);
    expect(m, "expert_latent_dim", LAT);
    expect(m, "routed_scale", RSCALE);
    expect(m, "num_shared_experts", 1);
    if (m.at("router_bias_space").str != "score" || m.at("renorm_strategy").str != "NORMALIZED_SIGMOID")
        throw std::runtime_error("params.json: unexpected routing");
    const Json& d = p.at("dsa");
    expect(d, "topk", TOPK);
    expect(d, "n_heads", IH);
    expect(d, "head_dim", ID);
    const Json& w = p.at("residual").at("wide_residual");
    expect(w, "num_residuals", WR);
    expect(w.at("retention"), "max_forget", MAXF);
}

std::string L(int ck, const char* rest) {
    return "layers." + std::to_string(ck) + "." + rest;
}

}  // namespace

void Engine::h2d(void* dst, const void* src, uint64_t bytes) {
    ck_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, st_), "upload");
    ck_cuda(cudaStreamSynchronize(st_), "upload");
}

void* Engine::dalloc(uint64_t bytes) {
    void* p = nullptr;
    ck_cuda(cudaMalloc(&p, bytes), "cudaMalloc");
    allocs_.push_back(p);
    return p;
}

float* Engine::upload_f32(const Tensor& t) {
    float* d = static_cast<float*>(dalloc(t.numel() * 4));
    upload_f32_to(d, t);
    return d;
}

void Engine::upload_f32_to(float* d, const Tensor& t) {
    if (t.dtype == DType::F32) {
        h2d(d, t.data, t.bytes);
    } else if (t.dtype == DType::BF16) {
        void* tmp = nullptr;
        ck_cuda(cudaMalloc(&tmp, t.bytes), "cudaMalloc");
        h2d(tmp, t.data, t.bytes);
        bf16_to_f32(static_cast<const uint16_t*>(tmp), d, t.numel(), st_);
        ck_cuda(cudaStreamSynchronize(st_), "bf16_to_f32");
        cudaFree(tmp);
    } else {
        throw std::runtime_error("upload_f32: unexpected dtype");
    }
}

Mat Engine::upload_bf16(const std::vector<const Tensor*>& parts, int cols) {
    Mat m;
    m.fmt = Fmt::BF16;
    m.cols = cols;
    for (auto* t : parts) m.rows += int(t->shape[0]);
    const bool c12 = o_.c12 && cols % 256 == 0;
    uint8_t* d = nullptr;
    if (c12)
        ck_cuda(cudaMalloc(&d, uint64_t(m.rows) * cols * 2), "cudaMalloc");
    else
        d = static_cast<uint8_t*>(dalloc(uint64_t(m.rows) * cols * 2));
    uint64_t off = 0;
    for (auto* t : parts) {
        h2d(d + off, t->data, t->bytes);
        off += t->bytes;
    }
    m.w = d;
    if (!c12) return m;
    uint8_t* p = nullptr;
    ck_cuda(cudaMalloc(&p, c12_bytes(m.rows, cols) + 4), "cudaMalloc");
    int* bad = reinterpret_cast<int*>(p + c12_bytes(m.rows, cols));
    ck_cuda(cudaMemsetAsync(bad, 0, 4, st_), "memset");
    to_c12(reinterpret_cast<const uint16_t*>(d), p, m.rows, cols, bad, st_);
    int h = 0;
    ck_cuda(cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st_), "to_c12");
    ck_cuda(cudaStreamSynchronize(st_), "to_c12");
    if (h) {
        std::fprintf(stderr, "m5: a %d x %d matrix stays BF16 (more than 16 exponents in a block of 256)\n", m.rows,
                     cols);
        cudaFree(p);
        allocs_.push_back(d);
        return m;
    }
    cudaFree(d);
    allocs_.push_back(p);
    wide_bytes_ = std::max(wide_bytes_, uint64_t(m.rows) * cols * 2);
    m.fmt = Fmt::C12;
    m.w = p;
    return m;
}

RoughMat Engine::upload_rough(const Tensor& t) {
    RoughMat m;
    m.rows = int(t.shape[0]);
    const uint64_t blocks = uint64_t(m.rows) * E / 32;
    m.codes = static_cast<uint32_t*>(dalloc(blocks * 8));
    m.scales = static_cast<uint16_t*>(dalloc(blocks * 2));
    void* tw = nullptr;
    ck_cuda(cudaMalloc(&tw, t.bytes), "cudaMalloc");
    h2d(tw, t.data, t.bytes);
    to_rough(static_cast<const uint16_t*>(tw), m, st_);
    ck_cuda(cudaStreamSynchronize(st_), "to_rough");
    cudaFree(tw);
    return m;
}

Mat Engine::upload_q4(const Tensor& t, int cols) {
    Mat m;
    m.fmt = Fmt::Q4;
    m.rows = int(t.shape[0]);
    m.cols = cols;
    auto* q = static_cast<uint8_t*>(dalloc(uint64_t(m.rows) * cols / 2));
    auto* f = static_cast<float*>(dalloc(uint64_t(m.rows) * cols / 32 * 4));
    void* tw = nullptr;
    ck_cuda(cudaMalloc(&tw, t.bytes), "cudaMalloc");
    h2d(tw, t.data, t.bytes);
    to_q4(static_cast<const uint16_t*>(tw), q, f, m.rows, cols, st_);
    ck_cuda(cudaStreamSynchronize(st_), "to_q4");
    cudaFree(tw);
    m.w = q;
    m.f = f;
    return m;
}

Mat Engine::upload_q8(const std::vector<const Tensor*>& parts, int cols, int bit) {
    return o_.q8 & bit ? to_int8(parts, cols) : upload_bf16(parts, cols);
}

Mat Engine::to_int8(const std::vector<const Tensor*>& parts, int cols) {
    Mat m;
    m.fmt = Fmt::Q8;
    m.cols = cols;
    for (auto* t : parts) m.rows += int(t->shape[0]);
    auto* q = static_cast<int8_t*>(dalloc(uint64_t(m.rows) * cols));
    auto* f = static_cast<float*>(dalloc(uint64_t(m.rows) * cols / 32 * 4));
    uint64_t row = 0;
    for (auto* t : parts) {
        void* tw = nullptr;
        ck_cuda(cudaMalloc(&tw, t->bytes), "cudaMalloc");
        h2d(tw, t->data, t->bytes);
        to_q8(static_cast<const uint16_t*>(tw), q + row * cols, f + row * cols / 32, t->shape[0], cols, st_);
        ck_cuda(cudaStreamSynchronize(st_), "to_q8");
        cudaFree(tw);
        row += uint64_t(t->shape[0]);
    }
    m.w = q;
    m.f = f;
    return m;
}

Mat Engine::upload_fp8(const std::vector<std::pair<const Tensor*, const Tensor*>>& parts, int cols) {
    if (o_.bf16_all) {
        std::vector<const Tensor*> w;
        for (auto& pr : parts) w.push_back(pr.first);
        return upload_bf16(w, cols);
    }
    Mat m;
    m.fmt = Fmt::FP8;
    m.cols = cols;
    for (auto& pr : parts) m.rows += int(pr.first->shape[0]);
    auto* w = static_cast<uint8_t*>(dalloc(uint64_t(m.rows) * cols));
    auto* s = static_cast<int8_t*>(dalloc(uint64_t(m.rows) * cols / 32));
    uint64_t row = 0;
    for (auto& pr : parts) {
        void *tw = nullptr, *ts = nullptr;
        ck_cuda(cudaMalloc(&tw, pr.first->bytes), "cudaMalloc");
        ck_cuda(cudaMalloc(&ts, pr.second->bytes), "cudaMalloc");
        h2d(tw, pr.first->data, pr.first->bytes);
        h2d(ts, pr.second->data, pr.second->bytes);
        int64_t rows = pr.first->shape[0];
        to_fp8(static_cast<const uint16_t*>(tw), static_cast<const float*>(ts), w + row * cols, s + row * cols / 32,
               rows, cols, st_);
        ck_cuda(cudaStreamSynchronize(st_), "to_fp8");
        cudaFree(tw);
        cudaFree(ts);
        row += rows;
    }
    m.w = w;
    m.s = s;
    return m;
}

Engine::Engine(const Options& o) : o_(o) {
    int low = 0, high = 0;
    if (o.stream_prio) ck_cuda(cudaDeviceGetStreamPriorityRange(&low, &high), "stream priorities");
    ck_cuda(cudaStreamCreateWithPriority(&st_, cudaStreamNonBlocking, high), "stream");
    ck_cuda(cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, low), "stream");
    ck_cuda(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming), "event");
    ck_cuda(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming), "event");
    ck_ = std::make_unique<Checkpoint>(o.dir);
    if (!o.mtp_file.empty())
        std::fprintf(stderr, "m5: %d MTP tensors from %s\n", ck_->override_with(o.mtp_file), o.mtp_file.c_str());
    std::string params = read_file(o.dir + "/params.json");
    Json p = Json::parse(params.data(), params.data() + params.size());
    check_params(p);
    blocks_ = blocks_of(p.at("hybrid_layer_pattern").str);
    load();
    alloc_state();
    live_ = std::make_unique<Live>();
    live_t0_ = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    watch_ = std::thread([this] { watch(); });
}

Engine::~Engine() {
    {
        std::lock_guard<std::mutex> g(watch_mu_);
        watch_stop_ = true;
    }
    watch_cv_.notify_all();
    if (watch_.joinable()) watch_.join();
    if (st_) cudaStreamSynchronize(st_);
    if (trace_) std::fclose(trace_);
    drop_graphs();
    if (store_) save_hits();
    while (!snaps_.empty()) drop_snap(snaps_.begin());
    store_.reset();
    cpu_.reset();
    for (void* p : {(void*)lat_h_, (void*)ycpu_h_, (void*)pos_h_, (void*)slat_h_, (void*)sycpu_h_, (void*)scpu_h_})
        if (p) cudaFreeHost(p);
    if (routed_) cudaEventDestroy(routed_);
    for (void* p : {(void*)emb_h_, (void*)ids_h_, (void*)slots_h_, (void*)tok_h_, (void*)pair_h_, (void*)tiles_h_})
        if (p) cudaFreeHost(p);
    for (void* p : {(void*)card_table_h_, (void*)card_ids_h_, (void*)table_h_, (void*)bell_h_, (void*)done_h_,
                    (void*)rids_h_, (void*)seq_h_, (void*)waited_h_, (void*)drafted_h_, (void*)rslots_h_,
                    (void*)rbell_h_, (void*)dtop_hv_, (void*)dtop_hi_, (void*)rough_count_h_})
        if (p) cudaFreeHost(p);
    for (void* p : allocs_) cudaFree(p);
    if (fork_) cudaEventDestroy(fork_);
    if (join_) cudaEventDestroy(join_);
    if (side_) cudaStreamDestroy(side_);
    if (st_) cudaStreamDestroy(st_);
}

void Engine::load() {
    const Checkpoint& c = *ck_;
    auto bf = [&](const std::string& n, std::vector<int64_t> s) { return &c.get(n, DType::BF16, s); };
    auto f32 = [&](const std::string& n, std::vector<int64_t> s) { return &c.get(n, DType::F32, s); };
    auto fp8 = [&](const std::string& n, int64_t r, int64_t cols) {
        return std::make_pair(bf(n + ".weight", {r, cols}), f32(n + ".qscale_weight", {r, cols / 32}));
    };
    auto vec = [&](const std::string& n, int64_t len) { return upload_f32(*bf(n, {len})); };
    auto attn_w = [&](const std::string& p) {
        AttnW a;
        a.x8 = upload_fp8(
            {fp8(p + "attention.wq", AQ, E), fp8(p + "attention.wk", AD, E), fp8(p + "attention.wv", AD, E)}, E);
        a.xb = upload_bf16(
            {bf(p + "attention.indexer.wk.weight", {ID, E}), bf(p + "attention.indexer.weights_proj.weight", {IH, E})},
            E);
        a.qb = upload_fp8({fp8(p + "attention.indexer.wq_b", IH * ID, E)}, E);
        a.wo = upload_fp8({fp8(p + "attention.wo", E, AQ)}, AQ);
        a.qn_w = vec(p + "attention.indexer.q_input_norm.weight", E);
        a.qn_b = vec(p + "attention.indexer.q_input_norm.bias", E);
        a.kn_w = vec(p + "attention.indexer.k_norm.weight", ID);
        a.kn_b = vec(p + "attention.indexer.k_norm.bias", ID);
        return a;
    };
    auto moe_w = [&](const std::string& p, bool reader) {
        MoeW m;
        m.rx = upload_bf16({bf(p + "gate.weight", {NE, E}), bf(p + "routed_expert_down_proj.weight", {LAT, E})}, E);
        m.up = upload_bf16({bf(p + "routed_expert_up_proj.weight", {E, LAT})}, LAT);
        m.sh1 = upload_fp8({fp8(p + "shared_experts.w1", SH, E)}, E);
        m.sh2 = upload_fp8({fp8(p + "shared_experts.w2", E, SH)}, SH);
        m.bias = upload_f32(*f32(p + "router_biases", {NE}));
        m.lat_norm = vec(p + "routed_expert_norm.weight", LAT);
        m.sc_norm = vec(p + "shortcut_moe_pre_norm.weight", E);
        m.sc_read = reader ? vec(p + "shortcut_moe_reader.read_logit", WR) : nullptr;
        return m;
    };
    bw_.resize(blocks_.size());
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const Block& b = blocks_[bi];
        BlockW& w = bw_[bi];
        int k = b.ck;
        if (b.mixer != Mixer::None) {
            w.mix_norm = vec(L(k, "attention_norm.weight"), E);
            w.mix_read = vec(L(k, "attention_connection.reader.read_logit"), WR);
            w.mix_write = vec(L(k, "attention_connection.writer.write_logit"), WR);
            w.mix_retain = vec(L(k, "attention_connection.writer.discount.retention_logit"), WR);
        }
        if (b.moe || b.dense) {
            w.ffn_norm = vec(L(k, "ffn_norm.weight"), E);
            w.ffn_read = vec(L(k, "ffn_connection.reader.read_logit"), WR);
            w.ffn_write = vec(L(k, "ffn_connection.writer.write_logit"), WR);
            w.ffn_retain = vec(L(k, "ffn_connection.writer.discount.retention_logit"), WR);
        }
        if (b.mixer == Mixer::Gdp) {
            GdpW g;
            const std::tuple<const char*, int, int> parts[] = {{"attention.wq.weight", GQ, 8},
                                                               {"attention.wk.weight", GKD, 16},
                                                               {"attention.wv.weight", GVD, 32},
                                                               {"attention.wo_gate.weight", GO, 64}};
            auto int8 = [&](int bit) { return (o_.q8 & (1 | bit)) != 0; };
            for (int p = 0, row = 0; p < 4;) {
                const bool q = int8(std::get<2>(parts[p]));
                const int first = row;
                std::vector<const Tensor*> run;
                for (; p < 4 && int8(std::get<2>(parts[p])) == q; ++p) {
                    run.push_back(bf(L(k, std::get<0>(parts[p])), {std::get<1>(parts[p]), E}));
                    row += std::get<1>(parts[p]);
                }
                g.proj.push_back({q ? to_int8(run, E) : upload_bf16(run, E), first});
            }
            g.pbd = upload_bf16(
                {bf(L(k, "attention.w_beta.weight"), {GH * NHH, E}), bf(L(k, "attention.w_decay.weight"), {GH, E})}, E);
            g.wo = upload_q8({bf(L(k, "attention.wo.weight"), {E, GO})}, GO, 2);
            g.conv = static_cast<float*>(dalloc(uint64_t(GCONV) * CK * 4));
            uint64_t off = 0;
            for (auto [name, rows] : {std::pair<const char*, int>{"attention.q_conv1d.weight", GQ},
                                      {"attention.k_conv1d.weight", GKD},
                                      {"attention.v_conv1d.weight", GVD}}) {
                upload_f32_to(g.conv + off, *bf(L(k, name), {rows, CK}));
                off += uint64_t(rows) * CK;
            }
            g.o_norm = vec(L(k, "attention.o_norm.weight"), GO);
            g.a_log = vec(L(k, "attention.decay.A_log"), GH);
            g.dt_bias = vec(L(k, "attention.decay.dt_bias"), GH);
            gdp_.push_back(g);
        } else if (b.mixer == Mixer::Attn) {
            attn_.push_back(attn_w(L(k, "")));
        }
        if (b.moe) moe_.push_back(moe_w(L(k, ""), true));
        if (b.dense) {
            DenseW d;
            d.w1 = upload_fp8({fp8(L(k, "ffn.ffn.w1"), FD, E)}, E);
            d.w2 = upload_fp8({fp8(L(k, "ffn.ffn.w2"), E, FD)}, FD);
            dense_.push_back(d);
        }
    }
    if (o_.mtp) {
        const std::string p = "mtp_layers.0.";
        mtp_.lin = upload_fp8({fp8("mtp_linear", E, 2 * E)}, 2 * E);
        mtp_.norm_e = vec("mtp_norm_e.weight", E);
        mtp_.norm_h = vec("mtp_norm_h.weight", E);
        mtp_.norm = vec("mtp_norm.weight", E);
        mtp_.attn_norm = vec(p + "attention_norm.weight", E);
        mtp_.ffn_norm = vec(p + "ffn_norm.weight", E);
        mtp_.a = attn_w(p);
        mtp_.m = moe_w(p, false);
    }
    // the head multiplies a few rows at a time (mv), so it is never widened: the buffer is sized by the other matrices
    const uint64_t widest = wide_bytes_;
    out_ = upload_q8({bf("output.weight", {V, E})}, E, 4);
    wide_bytes_ = widest;
    if (o_.mtp) draft_head_ = out_.fmt == Fmt::Q8 ? out_ : upload_q4(*bf("output.weight", {V, E}), E);
    if (o_.rough_head) {
        if (!o_.mtp || out_.fmt != Fmt::Q8)
            throw std::runtime_error("M5_ROUGH_HEAD: with drafts and the int8 output head (M5_Q8 bit 4)");
        rough_.exact = out_;
        rough_.rough = upload_rough(*bf("output.weight", {V, E}));
        rough_.margin = o_.rough_margin;
    }
    if (o_.mtp && !o_.draft_vocab.empty()) load_draft_vocab();
    final_norm_ = vec("norm.weight", E);
    readout_ = vec("wide_residual_readout.read_logit", WR);
    emb_ = reinterpret_cast<const uint16_t*>(bf("tok_embeddings.weight", {V, E})->data);
    c.release_except(*bf("tok_embeddings.weight", {V, E}));
}

void Engine::alloc_state() {
    const int C = o_.ctx;
    if (o_.mix < o_.chunk || o_.span < o_.mix) throw std::runtime_error("options: chunk <= mix <= span");
    auto f = [&](uint64_t n) { return static_cast<float*>(dalloc(n * 4)); };
    gdp_S_ = f(uint64_t(gdp_.size()) * GH * GK * GV);
    gdp_hist_ = f(uint64_t(gdp_.size()) * 3 * GCONV);
    auto grow = [&](uint64_t per) {
        kv_mem_.emplace_back(std::make_unique<Vmem>(uint64_t(C) * per), per);
        return kv_mem_.back().first->ptr();
    };
    auto cache = [&] {
        AttnCache c;
        c.cap = C;
        c.k = grow(AD);
        c.v = grow(AD);
        c.ik = grow(ID);
        c.ks = reinterpret_cast<float*>(grow(8));
        c.vs = reinterpret_cast<float*>(grow(8));
        c.iks = reinterpret_cast<float*>(grow(4));
        return c;
    };
    for (size_t i = 0; i < attn_.size(); ++i) cache_.push_back(cache());
    if (o_.mtp) {
        mtp_e_ = f(uint64_t(o_.mix) * E);
        mtp_pair_ = f(uint64_t(o_.mix) * 2 * E);
        mtp_u_ = f(uint64_t(o_.mix) * E);
        mtp_h_ = f(E);
        mtp_o_ = f(E);
        mtp_logits_ = f(V);
        vsnap_S_ = f(uint64_t(gdp_.size()) * (VMAX - 1) * GH * GK * GV);
        vsnap_h_ = f(uint64_t(gdp_.size()) * (VMAX - 1) * 3 * GCONV);
        vlogits_ = f(uint64_t(VMAX) * V);
        vcand_v_ = f(uint64_t(VMAX) * TOP_N_CAND);
        vcand_i_ = static_cast<int*>(dalloc(uint64_t(VMAX) * TOP_N_CAND * 4));
        vtop_v_ = f(uint64_t(VMAX) * TOP_N);
        vtop_i_ = static_cast<int*>(dalloc(uint64_t(VMAX) * TOP_N * 4));
        if (o_.rough_head) {
            rough_.scores = vlogits_;
            rough_.x = static_cast<int8_t*>(dalloc(uint64_t(VMAX) * E));
            rough_.x_scale = f(uint64_t(VMAX) * E / 32);
            rough_.bound = f(VMAX);
            rough_.y = f(uint64_t(VMAX) * ROUGH_CAP);
            rough_.ids = static_cast<int*>(dalloc(uint64_t(VMAX) * ROUGH_CAP * 4));
            rough_.count = static_cast<int*>(dalloc(VMAX * 4));
            ck_cuda(cudaMallocHost(&rough_count_h_, VMAX * 4), "pinned");
        }
        mtp_cache_ = cache();
        if (o_.draft_sample) {
            dtop_v_ = f(TOP_N);
            dtop_i_ = static_cast<int*>(dalloc(TOP_N * 4));
            ck_cuda(cudaMallocHost(&dtop_hv_, TOP_N * 4), "pinned");
            ck_cuda(cudaMallocHost(&dtop_hi_, TOP_N * 4), "pinned");
        }
    }
    if (o_.int8 && !o_.act8) throw std::runtime_error("m5: int8 prompt matmuls take 8-bit activations (act8)");
    const uint64_t S = o_.span, M = o_.mix, TD = o_.chunk;
    auto ws = [&](uint64_t per, uint64_t floor = 0) {
        span_mem_.push_back({std::make_unique<Vmem>(std::max(S * per, floor)), per, floor});
        SpanWs& w = span_mem_.back();
        if (!w.m->resize(std::max(TD * per, floor))) throw std::runtime_error("no VRAM for the span workspaces");
        return w.m->ptr();
    };
    auto fs = [&](uint64_t n) { return reinterpret_cast<float*>(ws(n * 4)); };
    span_rows_ = int(TD);
    R_ = fs(WR * E);
    rx_ = fs(E);
    xn_ = fs(E);
    u_ = fs(E);
    u2_ = fs(E);
    sh_ = fs(SH);
    rl_ = fs(RX);
    acc_ = fs(LAT);
    accn_ = fs(LAT);
    wts_ = f(S * K);
    y_ = fs(K * LAT);
    xm_ = f(M * E);
    um_ = f(M * E);
    proj_ = f(M * GPROJ);
    conv_ = f(M * GCONV);
    gdp_sc_ = f(M * GH * GSC);
    og_ = f(M * GO);
    ax_ = f(M * AXR);
    xq_ = f(M * E);
    qi_ = f(M * IH * ID);
    wi_ = f(M * IH);
    ao_ = f(M * AQ);
    attn_part_ = f(ATTN_PART_FLOATS);
    ff_ = f(M * FD);
    scores_ = reinterpret_cast<float*>(grow(uint64_t(SCORE_Q) * 4));
    kv_cap_ = std::min(C, o_.kv_step);
    for (auto& [m, per] : kv_mem_)
        if (!m->resize(uint64_t(kv_cap_) * per)) throw std::runtime_error("no VRAM for the attention caches");
    h_ = f(TD * K * FE);
    logits_ = f(V);
    if (o_.jitter != 0) {
        std::vector<float> j(E);
        for (int i = 0; i < E; ++i) j[i] = o_.jitter * float(std::sin(1.7 * i + 0.3));
        jit_ = f(E);
        h2d(jit_, j.data(), E * 4);
    }
    sel_ = static_cast<int*>(dalloc(M * TOPK * 4));
    topk_work_ = static_cast<int*>(dalloc(TOPK_WORK_INTS * 4));
    ck_cuda(cudaMemset(topk_work_, 0, TOPK_WORK_INTS * 4), "memset");
    ids_ = static_cast<int*>(dalloc(S * K * 4));
    next_ = static_cast<int*>(dalloc(4));
    next_p_ = f(1);
    pos_d_ = static_cast<int*>(dalloc(8));
    ck_cuda(cudaMallocHost(&pos_h_, 4), "pinned");
    xb_ = reinterpret_cast<uint16_t*>(ws(SH * 4, M * FD * 4));
    if (wide_bytes_) wide_ = static_cast<uint16_t*>(dalloc(wide_bytes_));
    latb_ = reinterpret_cast<uint16_t*>(ws(LAT * 4));
    hb_ = static_cast<uint16_t*>(dalloc(uint64_t(PMAX) * FE * 4));
    if (o_.int8) {
        x8_ = reinterpret_cast<int8_t*>(ws(SH, M * FD));
        x8s_ = reinterpret_cast<float*>(ws(SH / 8, M * FD / 8));
        lat8_ = reinterpret_cast<int8_t*>(ws(LAT));
        lat8s_ = reinterpret_cast<float*>(ws(LAT / 8));
        h8_ = static_cast<uint8_t*>(dalloc(uint64_t(PMAX) * FE));
        h8s_ = static_cast<float*>(dalloc(uint64_t(PMAX) * FE / 8));
    }
    emb_d_ = reinterpret_cast<uint16_t*>(ws(E * 2));
    slots_d_ = static_cast<const uint8_t**>(dalloc(TD * K * (sizeof(void*) + sizeof(int))));
    cpu_d_ = reinterpret_cast<int*>(slots_d_ + TD * K);
    tok_d_ = static_cast<int*>(dalloc(S * K * 4));
    pair_d_ = static_cast<int*>(dalloc(S * K * 4));
    const uint64_t maxtiles = S * K / 64 + NE;
    tiles_d_ = static_cast<GemmTile*>(dalloc(maxtiles * sizeof(GemmTile)));
    ck_cuda(cudaMallocHost(&emb_h_, S * E * 2), "pinned");
    ck_cuda(cudaMallocHost(&ids_h_, S * K * 4), "pinned");
    ck_cuda(cudaMallocHost(&slots_h_, TD * K * (sizeof(void*) + sizeof(int))), "pinned");
    cpu_h_ = reinterpret_cast<int*>(slots_h_ + TD * K);
    ck_cuda(cudaMallocHost(&tok_h_, S * K * 4), "pinned");
    ck_cuda(cudaMallocHost(&pair_h_, S * K * 4), "pinned");
    ck_cuda(cudaMallocHost(&tiles_h_, maxtiles * sizeof(GemmTile)), "pinned");
    cpu_ = std::make_unique<CpuExperts>(o_.cpu_threads);
    ck_cuda(cudaMallocHost(&lat_h_, TD * LAT * 4), "pinned");
    if (o_.draft_card && o_.mtp) {
        card_table_d_ = static_cast<const uint8_t**>(dalloc(uint64_t(NE) * sizeof(void*)));
        ck_cuda(cudaMallocHost(&card_table_h_, uint64_t(NE) * sizeof(void*)), "pinned");
        ck_cuda(cudaMallocHost(&card_ids_h_, uint64_t(VMAX) * K * 4), "pinned");
    }
    ck_cuda(cudaMallocHost(&ycpu_h_, TD * K * LAT * 4), "pinned");
    if (o_.span_cpu > 0) {
        ck_cuda(cudaMallocHost(&slat_h_, uint64_t(SPAN_CPU_T) * LAT * 4), "pinned");
        ck_cuda(cudaMallocHost(&sycpu_h_, uint64_t(SPAN_CPU_ROWS) * LAT * 4), "pinned");
        ck_cuda(cudaMallocHost(&scpu_h_, uint64_t(SPAN_CPU_T) * K * 4), "pinned");
        scpu_d_ = static_cast<int*>(dalloc(uint64_t(SPAN_CPU_T) * K * 4));
    }
    ck_cuda(cudaEventCreateWithFlags(&routed_, cudaEventDisableTiming), "event");
    size_t freeb = 0, total = 0;
    ck_cuda(cudaMemGetInfo(&freeb, &total), "cudaMemGetInfo");
    int64_t room = int64_t(freeb) - o_.vram_keep_mib * (1 << 20);
    int slots = room > 0 ? int(room / int64_t(SLOT)) : 0;
    if (slots < 2 * NE) throw std::runtime_error("not enough VRAM for the routed experts (a bank and a resident set)");
    pool_mem_ = std::make_unique<Vmem>(uint64_t(slots) * SLOT);
    vis_mem_ = std::make_unique<Vmem>(Vision::work_bytes(Vision::MAXSIDE, Vision::MAXSIDE));
    img_mem_ = std::make_unique<Vmem>(uint64_t(MAX_IMAGE_ROWS) * E * 4);
    img_pos_d_ = static_cast<int*>(dalloc(uint64_t(std::max(o_.span, o_.chunk)) * 4));
    if (!pool_mem_->resize(uint64_t(slots) * SLOT)) throw std::runtime_error("no VRAM for the expert pool");
    pool_ = pool_mem_->ptr();
    pool_res_ = slots - NE;
    const bool file = !o_.experts.empty();
    std::vector<std::array<Part, 4>> src = expert_parts(*ck_, blocks_, o_.mtp || file);
    if (file) src = expert_file_parts(o_.experts, src);
    if (file && !o_.mtp) src.resize(src.size() - NE);
    int64_t ram_mib = meminfo_mib("MemTotal");
    if (ram_mib < 0) throw std::runtime_error("cannot read the RAM size (/proc/meminfo)");
    uint64_t ram = ram_mib > o_.ram_keep_mib ? uint64_t(ram_mib - o_.ram_keep_mib) << 20 : 0;
    ram = std::min<uint64_t>(ram, uint64_t(src.size()) * SLOT);
    if (o_.ram_max_mib > 0) ram = std::min<uint64_t>(ram, uint64_t(o_.ram_max_mib) << 20);
    uses_.assign(src.size(), 0);
    store_ = std::make_unique<Store>(int(src.size()), std::move(src), pool_, slots - NE, NE, ram, o_.ram_keep_mib,
                                     LOAD_THREADS, uses_.data());
    store_->set_heat(o_.heat_half_life, o_.heat_margin);
    store_->set_keep_copies(o_.ram_copies);
    store_->set_cold_cap(o_.prompt_ram);
    if (!o_.route_trace.empty() && !(trace_ = std::fopen(o_.route_trace.c_str(), "wb")))
        throw std::runtime_error(o_.route_trace + ": cannot write the route trace");
    if (o_.one_graph) {
        nkeys_ = int(uses_.size());
        const int nmoe = int(moe_.size());
        table_d_ = static_cast<const uint8_t**>(dalloc(uint64_t(nkeys_) * sizeof(void*)));
        ck_cuda(cudaMallocHost(&table_h_, uint64_t(nkeys_) * sizeof(void*)), "pinned");
        ck_cuda(cudaMallocHost(&bell_h_, uint64_t(nmoe + 1) * 4), "pinned");
        ck_cuda(cudaMallocHost(&done_h_, uint64_t(nmoe + 1) * 4), "pinned");
        ck_cuda(cudaMallocHost(&rids_h_, uint64_t(nmoe + 1) * VMAX * K * 4), "pinned");
        ck_cuda(cudaMallocHost(&drafted_h_, 8), "pinned");
        ck_cuda(cudaMallocHost(&seq_h_, 4), "pinned");
        ck_cuda(cudaMallocHost(&waited_h_, 16), "pinned");
        std::memset(bell_h_, 0, uint64_t(nmoe + 1) * 4);
        std::memset(done_h_, 0, uint64_t(nmoe + 1) * 4);
        *seq_h_ = 0;
        waited_h_[0] = waited_h_[1] = 0;
        if (o_.gpu_ram > 0) {
            int direct = 0;
            ck_cuda(cudaDeviceGetAttribute(&direct, cudaDevAttrCanUseHostPointerForRegisteredMem, 0), "device");
            if (!direct) throw std::runtime_error("M5_GPU_RAM: this device cannot read pinned RAM by its address");
            ck_cuda(cudaMallocHost(&rslots_h_, uint64_t(nmoe) * VMAX * K * sizeof(void*)), "pinned");
            ck_cuda(cudaMallocHost(&rbell_h_, uint64_t(nmoe) * 4), "pinned");
            std::memset(rslots_h_, 0, uint64_t(nmoe) * VMAX * K * sizeof(void*));
            std::memset(rbell_h_, 0, uint64_t(nmoe) * 4);
            rlist_d_ = static_cast<RamList*>(dalloc(sizeof(RamList)));
        }
        seq_d_ = static_cast<unsigned*>(dalloc(4));
        nmiss_d_ = static_cast<int*>(dalloc(4));
    }
    if (!o_.experts.empty()) store_->set_grouped_source();
    {  // the top resident slots a full span's workspaces borrow are not stable: their experts keep their RAM copies
        uint64_t take = 0;
        for (const SpanWs& w : span_mem_)
            take += std::max(uint64_t(o_.span) * w.per, w.floor) - std::max(uint64_t(o_.chunk) * w.per, w.floor);
        store_->set_stable(std::max(0, store_->resident_slots() - int(take / SLOT) - 1));
    }
    preload();
    std::fprintf(
        stderr,
        "m5: %d experts resident in VRAM (%d in the bank's slots while decoding), %d in pinned RAM, the attention "
        "caches mapped for %d positions\n",
        store_->vram_slots(), store_->vram_slots() - store_->resident_slots(), store_->ram_slots(), kv_cap_);
    reset();
}

void Engine::drop_snap(std::map<int, Snap>::iterator it) {
    cudaFreeHost(it->second.S);
    cudaFreeHost(it->second.hist);
    snaps_.erase(it);
}

void Engine::save(int id) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    const uint64_t sb = gdp_.size() * GH * GK * GV * 4, hb = gdp_.size() * 3 * GCONV * 4;
    auto it = snaps_.find(id);
    if (it == snaps_.end()) {
        Snap n{0, nullptr, nullptr};
        ck_cuda(cudaMallocHost(&n.S, sb), "pinned");
        if (cudaMallocHost(&n.hist, hb) != cudaSuccess) {
            cudaFreeHost(n.S);
            throw std::runtime_error("save: no pinned memory for a checkpoint");
        }
        it = snaps_.emplace(id, n).first;
    }
    it->second.pos = pos_;
    ck_cuda(cudaMemcpyAsync(it->second.S, gdp_S_, sb, cudaMemcpyDeviceToHost, st_), "save");
    ck_cuda(cudaMemcpyAsync(it->second.hist, gdp_hist_, hb, cudaMemcpyDeviceToHost, st_), "save");
    ck_cuda(cudaStreamSynchronize(st_), "save");
}

void Engine::restore(int id) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    auto it = snaps_.find(id);
    if (it == snaps_.end()) throw std::runtime_error("restore: no such checkpoint");
    const uint64_t sb = gdp_.size() * GH * GK * GV * 4, hb = gdp_.size() * 3 * GCONV * 4;
    ck_cuda(cudaMemcpyAsync(gdp_S_, it->second.S, sb, cudaMemcpyHostToDevice, st_), "restore");
    ck_cuda(cudaMemcpyAsync(gdp_hist_, it->second.hist, hb, cudaMemcpyHostToDevice, st_), "restore");
    ck_cuda(cudaStreamSynchronize(st_), "restore");
    pos_ = it->second.pos;
    mtp_wait_ = -2;
}

// least used first, so the most used end up the most recent
void Engine::preload() {
    if (o_.hits.empty()) return;
    std::ifstream f(o_.hits, std::ios::binary);
    if (!f) return;
    std::vector<uint32_t> h(uses_.size(), 0);
    f.seekg(0, std::ios::end);
    const uint64_t bytes = uint64_t(f.tellg());
    f.seekg(0);
    const uint64_t model = moe_.size() * NE * 4, with_mtp = model + NE * 4;
    if ((bytes != model && bytes != with_mtp) ||
        !f.read(reinterpret_cast<char*>(h.data()), std::min<uint64_t>(bytes, h.size() * 4)))
        throw std::runtime_error(o_.hits + ": not this model's hit counts");
    uses_ = h;
    const int n = int(uses_.size() / NE), nv = store_->vram_slots() / n, nr = (store_->ram_slots() - NE) / n;
    for (int m = 0; m < n; ++m) {
        std::vector<int> e(NE);
        for (int i = 0; i < NE; ++i) e[i] = i;
        std::sort(e.begin(), e.end(), [&](int a, int b) { return h[m * NE + a] > h[m * NE + b]; });
        store_->begin_step();
        for (int i = std::min(NE, nv + nr) - 1; i >= nv; --i)
            if (h[m * NE + e[i]] > 0) store_->prefetch_ram(m * NE + e[i]);
        for (int i = std::min(NE, nv) - 1; i >= 0; --i)
            if (h[m * NE + e[i]] > 0) store_->promote(m * NE + e[i]);
        store_->wait(st_);  // a layer's reads done before the next layer's take slots
    }
    ck_cuda(cudaStreamSynchronize(st_), "preload");
    store_->seed_heat();
}

void Engine::save_hits() const {
    if (o_.hits.empty()) return;
    std::string tmp = o_.hits + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.write(reinterpret_cast<const char*>(uses_.data()), uses_.size() * 4)) return;
    }
    std::rename(tmp.c_str(), o_.hits.c_str());
}

void Engine::drop_graphs() {
    for (auto& g : one_) {
        if (g) cudaGraphExecDestroy(g);
        g = nullptr;
    }
    for (auto& g : dgraph_) {
        if (g) cudaGraphExecDestroy(g);
        g = nullptr;
    }
    for (auto& g : pre_) {
        for (auto e : g) cudaGraphExecDestroy(e);
        g.clear();
    }
    for (auto& g : post_) {
        for (auto e : g) cudaGraphExecDestroy(e);
        g.clear();
    }
}

uint64_t Engine::kv_bytes(int cap) const {
    const uint64_t g = Vmem::granule();
    uint64_t b = 0;
    for (const auto& [m, per] : kv_mem_) b += (uint64_t(cap) * per + g - 1) / g * g;
    return b;
}

void Engine::span_fit(int rows) {
    rows = std::max(rows, o_.chunk);
    if (rows == span_rows_) return;
    store_->wait(st_);
    ck_cuda(cudaStreamSynchronize(st_), "span workspaces");
    const uint64_t g = Vmem::granule();
    auto pool_bytes = [&](int r) { return (uint64_t(NE + r) * SLOT + g - 1) / g * g; };
    auto bytes = [&](int r) {
        uint64_t b = 0;
        for (const SpanWs& w : span_mem_) b += (std::max(uint64_t(r) * w.per, w.floor) + g - 1) / g * g;
        return b;
    };
    auto map = [&](int r) {
        bool ok = true;
        for (SpanWs& w : span_mem_) ok = w.m->resize(std::max(uint64_t(r) * w.per, w.floor)) && ok;
        return ok;
    };
    int res = store_->resident_slots();
    if (rows > span_rows_) {
        if (span_res_ < 0) span_res_ = res;
        const uint64_t more = bytes(rows) - bytes(span_rows_);
        while (res >= NE && pool_bytes(store_->resident_slots()) - pool_bytes(res) < more) --res;
        for (;;) {
            if (res < NE) throw std::runtime_error("no VRAM for a span of " + std::to_string(rows) + " tokens");
            store_->hold(res, store_->resident_slots());
            store_->set_resident(res);
            pool_mem_->resize(pool_bytes(res));
            if (map(rows)) break;
            res -= 64;  // the device had less to give than the granules freed
        }
    } else {
        map(rows);
        if (span_res_ > res && pool_mem_->resize(pool_bytes(span_res_))) store_->set_resident(span_res_);
        span_res_ = -1;
        store_->reinstate();
    }
    span_rows_ = rows;
}

void Engine::kv_fit(int need) {
    const int cap = std::min(o_.ctx, std::max(o_.kv_step, (need + o_.kv_step - 1) / o_.kv_step * o_.kv_step));
    if (cap == kv_cap_) return;
    store_->wait(st_);
    ck_cuda(cudaStreamSynchronize(st_), "attention cache");
    auto map = [&](int c) {
        bool ok = true;
        for (auto& [m, per] : kv_mem_) ok = m->resize(uint64_t(c) * per) && ok;
        return ok;
    };
    const uint64_t g = Vmem::granule();
    auto pool_bytes = [&](int r) { return (uint64_t(NE + r) * SLOT + g - 1) / g * g; };
    int res = store_->resident_slots();
    if (cap > kv_cap_) {
        res_at_[kv_cap_] = res;
        const uint64_t more = kv_bytes(cap) - kv_bytes(kv_cap_);
        while (res >= NE && pool_bytes(store_->resident_slots()) - pool_bytes(res) < more) --res;
        for (;;) {
            if (res < NE) throw std::runtime_error("no VRAM for " + std::to_string(cap) + " attention positions");
            store_->set_resident(res);
            pool_mem_->resize(pool_bytes(res));
            if (map(cap)) break;
            res -= 64;  // the device had less to give than the granules freed
        }
    } else {
        const uint64_t freed = kv_bytes(kv_cap_) - kv_bytes(cap);
        map(cap);
        const int was = res;
        const auto before = res_at_.find(cap);
        if (before != res_at_.end() && before->second > was && pool_mem_->resize(pool_bytes(before->second))) {
            store_->set_resident(before->second);
        } else {
            while (res < pool_res_ && pool_bytes(res + 1) - pool_bytes(was) <= freed) ++res;
            if (res > was && pool_mem_->resize(pool_bytes(res))) store_->set_resident(res);
        }
        res_at_.erase(res_at_.upper_bound(cap), res_at_.end());
    }
    size_t fr = 0, tot = 0;
    ck_cuda(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
    std::fprintf(stderr,
                 "m5: attention caches hold %d positions, %d experts resident in VRAM (and %d in the bank's slots "
                 "while decoding), %zu MiB free\n",
                 cap, store_->resident_slots(), NE, fr >> 20);
    kv_cap_ = cap;
    drop_graphs();
}

bool Engine::has_vision() const {
    return ck_->has("vision_encoder.patch_conv.weight");
}

void Engine::drop_images() {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    img_n_ = img_used_ = 0;
    img_mem_->resize(0);
}

int Engine::encode_image(const float* pixels, int h, int w, int skip) {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    if (!has_vision()) throw std::runtime_error("image: the checkpoint has no vision encoder");
    if (!vision_) vision_ = std::make_unique<Vision>(*ck_);
    if (h <= 0 || w <= 0 || h % Vision::CELL || w % Vision::CELL || h > Vision::MAXSIDE || w > Vision::MAXSIDE)
        throw std::runtime_error("image: sides multiples of 28 up to 1540");
    const int cells = (h / Vision::CELL) * (w / Vision::CELL);
    if (skip < 0 || skip >= cells) throw std::runtime_error("image: rows to skip out of range");
    if (img_used_ == img_n_) img_n_ = img_used_ = 0;
    if (uint64_t(img_n_ + cells) > MAX_IMAGE_ROWS)
        throw std::runtime_error("image: more image rows than a prompt holds");
    store_->wait(st_);
    ck_cuda(cudaStreamSynchronize(st_), "image");
    const uint64_t g = Vmem::granule(), work = Vision::work_bytes(h, w), rows = uint64_t(img_n_ + cells) * E * 4;
    auto up = [&](uint64_t b) { return (b + g - 1) / g * g; };
    auto pool_bytes = [&](int r) { return up(uint64_t(NE + r) * SLOT); };
    const uint64_t need = up(work) + (up(rows) > img_mem_->mapped() ? up(rows) - img_mem_->mapped() : 0);
    const int was = store_->resident_slots();
    int res = was;
    while (res >= NE && pool_bytes(was) - pool_bytes(res) < need) --res;
    for (;;) {
        if (res < NE) throw std::runtime_error("no VRAM to encode an image");
        store_->hold(res, store_->resident_slots());
        store_->set_resident(res);
        pool_mem_->resize(pool_bytes(res));
        if (vis_mem_->resize(work) && img_mem_->resize(rows)) break;
        res -= 64;
    }
    float* rows_d = reinterpret_cast<float*>(img_mem_->ptr()) + uint64_t(img_n_) * E;
    vision_->encode(pixels, h, w, vis_mem_->ptr(), rows_d, st_);
    drop_rows(rows_d, cells, skip, E, st_);
    ck_cuda(cudaStreamSynchronize(st_), "image");
    img_n_ += cells - skip;
    vis_mem_->resize(0);
    int back = was;
    while (back > res && !pool_mem_->resize(pool_bytes(back))) --back;
    store_->set_resident(back);
    store_->reinstate();
    drop_graphs();
    std::fprintf(stderr, "m5: an image of %d x %d encoded (%d rows, %d kept), %d experts resident in VRAM\n", w, h,
                 cells, cells - skip, back);
    return cells - skip;
}

void Engine::reset() {
    std::lock_guard<std::recursive_mutex> run(run_mu_);
    drop_images();
    ck_cuda(cudaMemsetAsync(gdp_S_, 0, gdp_.size() * GH * GK * GV * 4, st_), "memset");
    ck_cuda(cudaMemsetAsync(gdp_hist_, 0, gdp_.size() * 3 * GCONV * 4, st_), "memset");
    ck_cuda(cudaStreamSynchronize(st_), "reset");
    save_hits();
    pos_ = 0;
    mtp_wait_ = -2;
    hist_.clear();
    while (!snaps_.empty()) drop_snap(snaps_.begin());
    for (size_t i = dv_base_; i < dv_ids_.size(); ++i) dv_in_[dv_ids_[i]] = 0;
    if (!dv_ids_.empty()) dv_ids_.resize(dv_base_);
    dv_seen_ = 0;
}

void Engine::load_draft_vocab() {
    if (!o_.one_graph || o_.draft_card) throw std::runtime_error("M5_DRAFT_VOCAB: drafts in one graph (M5_ONE_GRAPH)");
    std::ifstream f(o_.draft_vocab, std::ios::binary);
    std::vector<int32_t> ids;
    for (int32_t id; f.read(reinterpret_cast<char*>(&id), 4);) ids.push_back(id);
    if (ids.empty()) throw std::runtime_error("M5_DRAFT_VOCAB: no token ids in " + o_.draft_vocab);
    const size_t n = std::min<size_t>({ids.size(), size_t(std::max(1, o_.draft_vocab_n)), size_t(DV_CAP)});
    dv_in_.assign(V, 0);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= V) throw std::runtime_error("M5_DRAFT_VOCAB: a token id out of range");
        if (!dv_in_[ids[i]]) dv_in_[ids[i]] = 1, dv_ids_.push_back(ids[i]);
    }
    dv_base_ = dv_ids_.size();
    dv_ids_d_ = static_cast<int*>(dalloc(uint64_t(DV_CAP) * 4));
    dv_n_d_ = static_cast<int*>(dalloc(4));
    std::fprintf(stderr, "m5: drafts read %zu head rows of %s and the conversation's tokens\n", dv_base_,
                 o_.draft_vocab.c_str());
}

void Engine::sync_draft_vocab() {
    dv_seen_ = std::min(dv_seen_, hist_.size());
    for (; dv_seen_ < hist_.size(); ++dv_seen_) {
        const int t = hist_[dv_seen_];
        if (t >= 0 && !dv_in_[t] && dv_ids_.size() < size_t(DV_CAP)) dv_in_[t] = 1, dv_ids_.push_back(t);
    }
    if (dv_sent_ == dv_ids_.size()) return;
    if (dv_ids_.size() > dv_sent_)
        ck_cuda(cudaMemcpyAsync(dv_ids_d_ + dv_sent_, dv_ids_.data() + dv_sent_, (dv_ids_.size() - dv_sent_) * 4,
                                cudaMemcpyHostToDevice, st_),
                "draft vocabulary");
    dv_sent_ = dv_ids_.size();
    const int n = int(dv_sent_);
    ck_cuda(cudaMemcpyAsync(dv_n_d_, &n, 4, cudaMemcpyHostToDevice, st_), "draft vocabulary");
    ck_cuda(cudaStreamSynchronize(st_), "draft vocabulary");
}

void Engine::trace_routes(int kind, int layer, int T, const int* ids) {
    if (!trace_) return;
    const int32_t head[5] = {kind, layer, T, store_->resident_slots(), store_->ram_slots()};
    trace_ids_.assign(ids, ids + uint64_t(T) * K);
    if (std::fwrite(head, sizeof(head), 1, trace_) != 1 ||
        std::fwrite(trace_ids_.data(), 2, trace_ids_.size(), trace_) != trace_ids_.size())
        throw std::runtime_error(o_.route_trace + ": the route trace could not be written");
}

}  // namespace m5
