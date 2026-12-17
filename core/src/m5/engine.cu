#include <cmath>
#include <cstring>
#include <stdexcept>

#include "engine.hpp"
#include "json.hpp"

namespace m5 {

using namespace geo;

namespace {

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int STAGE = 16;  // experts in flight from the checkpoint to the pool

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
    auto* d = static_cast<uint8_t*>(dalloc(uint64_t(m.rows) * cols * 2));
    uint64_t off = 0;
    for (auto* t : parts) {
        h2d(d + off, t->data, t->bytes);
        off += t->bytes;
    }
    m.w = d;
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
    ck_cuda(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "stream");
    ck_ = std::make_unique<Checkpoint>(o.dir);
    std::string params = read_file(o.dir + "/params.json");
    Json p = Json::parse(params.data(), params.data() + params.size());
    check_params(p);
    blocks_ = blocks_of(p.at("hybrid_layer_pattern").str);
    load();
    alloc_state();
}

Engine::~Engine() {
    if (st_) cudaStreamSynchronize(st_);
    while (!snaps_.empty()) drop_snap(snaps_.begin());
    for (auto e : stage_ev_) cudaEventDestroy(e);
    if (stage_) cudaFreeHost(stage_);
    if (emb_h_) cudaFreeHost(emb_h_);
    if (ids_h_) cudaFreeHost(ids_h_);
    if (slots_h_) cudaFreeHost(slots_h_);
    for (void* p : allocs_) cudaFree(p);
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
            g.proj = upload_bf16(
                {bf(L(k, "attention.wq.weight"), {GQ, E}), bf(L(k, "attention.wk.weight"), {GKD, E}),
                 bf(L(k, "attention.wv.weight"), {GVD, E}), bf(L(k, "attention.wo_gate.weight"), {GO, E}),
                 bf(L(k, "attention.w_beta.weight"), {GH * NHH, E}), bf(L(k, "attention.w_decay.weight"), {GH, E})},
                E);
            g.wo = upload_bf16({bf(L(k, "attention.wo.weight"), {E, GO})}, GO);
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
            AttnW a;
            a.x8 = upload_fp8(
                {fp8(L(k, "attention.wq"), AQ, E), fp8(L(k, "attention.wk"), AD, E), fp8(L(k, "attention.wv"), AD, E)},
                E);
            a.xb = upload_bf16({bf(L(k, "attention.indexer.wk.weight"), {ID, E}),
                                bf(L(k, "attention.indexer.weights_proj.weight"), {IH, E})},
                               E);
            a.qb = upload_fp8({fp8(L(k, "attention.indexer.wq_b"), IH * ID, E)}, E);
            a.wo = upload_fp8({fp8(L(k, "attention.wo"), E, AQ)}, AQ);
            a.qn_w = vec(L(k, "attention.indexer.q_input_norm.weight"), E);
            a.qn_b = vec(L(k, "attention.indexer.q_input_norm.bias"), E);
            a.kn_w = vec(L(k, "attention.indexer.k_norm.weight"), ID);
            a.kn_b = vec(L(k, "attention.indexer.k_norm.bias"), ID);
            attn_.push_back(a);
        }
        if (b.moe) {
            MoeW m;
            m.rx = upload_bf16({bf(L(k, "gate.weight"), {NE, E}), bf(L(k, "routed_expert_down_proj.weight"), {LAT, E})},
                               E);
            m.up = upload_bf16({bf(L(k, "routed_expert_up_proj.weight"), {E, LAT})}, LAT);
            m.sh1 = upload_fp8({fp8(L(k, "shared_experts.w1"), SH, E)}, E);
            m.sh2 = upload_fp8({fp8(L(k, "shared_experts.w2"), E, SH)}, SH);
            m.bias = upload_f32(*f32(L(k, "router_biases"), {NE}));
            m.lat_norm = vec(L(k, "routed_expert_norm.weight"), LAT);
            m.sc_norm = vec(L(k, "shortcut_moe_pre_norm.weight"), E);
            m.sc_read = vec(L(k, "shortcut_moe_reader.read_logit"), WR);
            for (int e = 0; e < NE; ++e) {
                std::string pre = L(k, "experts.") + std::to_string(e);
                m.src[e][0] = c.get(pre + ".w1.weight", DType::U8, {FE, LAT / 2}).data;
                m.src[e][1] = c.get(pre + ".w1.weight_scale", DType::U8, {FE, LAT / 32}).data;
                m.src[e][2] = c.get(pre + ".w2.weight", DType::U8, {LAT, FE / 2}).data;
                m.src[e][3] = c.get(pre + ".w2.weight_scale", DType::U8, {LAT, FE / 32}).data;
            }
            moe_.push_back(m);
        }
        if (b.dense) {
            DenseW d;
            d.w1 = upload_fp8({fp8(L(k, "ffn.ffn.w1"), FD, E)}, E);
            d.w2 = upload_fp8({fp8(L(k, "ffn.ffn.w2"), E, FD)}, FD);
            dense_.push_back(d);
        }
    }
    out_ = upload_bf16({bf("output.weight", {V, E})}, E);
    final_norm_ = vec("norm.weight", E);
    readout_ = vec("wide_residual_readout.read_logit", WR);
    emb_ = reinterpret_cast<const uint16_t*>(bf("tok_embeddings.weight", {V, E})->data);
}

void Engine::alloc_state() {
    const int TM = o_.chunk, C = o_.ctx;
    auto f = [&](uint64_t n) { return static_cast<float*>(dalloc(n * 4)); };
    gdp_S_ = f(uint64_t(gdp_.size()) * GH * GK * GV);
    gdp_hist_ = f(uint64_t(gdp_.size()) * 3 * GCONV);
    for (size_t i = 0; i < attn_.size(); ++i) {
        AttnCache c;
        c.cap = C;
        c.k = static_cast<uint8_t*>(dalloc(uint64_t(C) * AD));
        c.v = static_cast<uint8_t*>(dalloc(uint64_t(C) * AD));
        c.ik = static_cast<uint8_t*>(dalloc(uint64_t(C) * ID));
        c.ks = f(uint64_t(C) * 2);
        c.vs = f(uint64_t(C) * 2);
        c.iks = f(C);
        cache_.push_back(c);
    }
    R_ = f(uint64_t(TM) * WR * E);
    Rin_ = f(uint64_t(TM) * WR * E);
    xn_ = f(uint64_t(TM) * E);
    rx_ = f(uint64_t(TM) * E);
    u_ = f(uint64_t(TM) * E);
    u2_ = f(uint64_t(TM) * E);
    proj_ = f(uint64_t(TM) * GPROJ);
    conv_ = f(uint64_t(TM) * GCONV);
    og_ = f(uint64_t(TM) * GO);
    ax_ = f(uint64_t(TM) * AXR);
    xq_ = f(uint64_t(TM) * E);
    qi_ = f(uint64_t(TM) * IH * ID);
    wi_ = f(uint64_t(TM) * IH);
    ao_ = f(uint64_t(TM) * AQ);
    rl_ = f(uint64_t(TM) * RX);
    h_ = f(uint64_t(TM) * K * FE);
    y_ = f(uint64_t(TM) * K * LAT);
    wts_ = f(uint64_t(TM) * K);
    acc_ = f(uint64_t(TM) * LAT);
    accn_ = f(uint64_t(TM) * LAT);
    sh_ = f(uint64_t(TM) * SH);
    ff_ = f(uint64_t(TM) * FD);
    scores_ = f(uint64_t(TM) * C);
    logits_ = f(V);
    sel_ = static_cast<int*>(dalloc(uint64_t(TM) * TOPK * 4));
    ids_ = static_cast<int*>(dalloc(uint64_t(TM) * K * 4));
    next_ = static_cast<int*>(dalloc(4));
    emb_d_ = static_cast<uint16_t*>(dalloc(uint64_t(TM) * E * 2));
    slots_d_ = static_cast<const uint8_t**>(dalloc(uint64_t(TM) * K * sizeof(void*)));
    ck_cuda(cudaMallocHost(&emb_h_, uint64_t(TM) * E * 2), "pinned");
    ck_cuda(cudaMallocHost(&ids_h_, uint64_t(TM) * K * 4), "pinned");
    ck_cuda(cudaMallocHost(&slots_h_, uint64_t(TM) * K * sizeof(void*)), "pinned");
    ck_cuda(cudaMallocHost(&stage_, STAGE * SLOT), "pinned");
    stage_ev_.resize(STAGE);
    for (auto& e : stage_ev_) {
        ck_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        ck_cuda(cudaEventRecord(e, st_), "event");
    }
    size_t freeb = 0, total = 0;
    ck_cuda(cudaMemGetInfo(&freeb, &total), "cudaMemGetInfo");
    int64_t room = int64_t(freeb) - o_.vram_keep_mib * (1 << 20);
    nslots_ = room > 0 ? int(room / int64_t(SLOT)) : 0;
    if (nslots_ < TM * K) throw std::runtime_error("not enough VRAM for the routed expert cache");
    pool_ = static_cast<uint8_t*>(dalloc(uint64_t(nslots_) * SLOT));
    slot_of_.assign(moe_.size() * NE, -1);
    owner_.assign(nslots_, -1);
    stamp_.assign(nslots_, 0);
    lru_pos_.resize(nslots_);
    for (int s = 0; s < nslots_; ++s) lru_pos_[s] = lru_.insert(lru_.end(), s);
    reset();
}

void Engine::drop_snap(std::map<int, Snap>::iterator it) {
    cudaFreeHost(it->second.S);
    cudaFreeHost(it->second.hist);
    snaps_.erase(it);
}

void Engine::save(int id) {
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
    auto it = snaps_.find(id);
    if (it == snaps_.end()) throw std::runtime_error("restore: no such checkpoint");
    const uint64_t sb = gdp_.size() * GH * GK * GV * 4, hb = gdp_.size() * 3 * GCONV * 4;
    ck_cuda(cudaMemcpyAsync(gdp_S_, it->second.S, sb, cudaMemcpyHostToDevice, st_), "restore");
    ck_cuda(cudaMemcpyAsync(gdp_hist_, it->second.hist, hb, cudaMemcpyHostToDevice, st_), "restore");
    ck_cuda(cudaStreamSynchronize(st_), "restore");
    pos_ = it->second.pos;
}

void Engine::reset() {
    ck_cuda(cudaMemsetAsync(gdp_S_, 0, gdp_.size() * GH * GK * GV * 4, st_), "memset");
    ck_cuda(cudaMemsetAsync(gdp_hist_, 0, gdp_.size() * 3 * GCONV * 4, st_), "memset");
    ck_cuda(cudaStreamSynchronize(st_), "reset");
    pos_ = 0;
    while (!snaps_.empty()) drop_snap(snaps_.begin());
}

void Engine::ensure_experts(int moe_i, int P) {
    ++call_;
    const MoeW& m = moe_[moe_i];
    for (int p = 0; p < P; ++p) {
        int key = moe_i * NE + ids_h_[p];
        int s = slot_of_[key];
        ++stats_.expert_uses;
        if (s < 0) {
            s = lru_.front();
            while (stamp_[s] == call_) {
                lru_.splice(lru_.end(), lru_, lru_.begin());
                s = lru_.front();
            }
            if (owner_[s] >= 0) slot_of_[owner_[s]] = -1;
            owner_[s] = key;
            slot_of_[key] = s;
            int r = stage_next_++ % STAGE;
            ck_cuda(cudaEventSynchronize(stage_ev_[r]), "stage");
            uint8_t* dst = stage_ + uint64_t(r) * SLOT;
            const uint64_t sz[4] = {W1B, S1B, W2B, S2B};
            for (int i = 0; i < 4; ++i) std::memcpy(dst, m.src[ids_h_[p]][i], sz[i]), dst += sz[i];
            ck_cuda(cudaMemcpyAsync(pool_ + uint64_t(s) * SLOT, stage_ + uint64_t(r) * SLOT, SLOT,
                                    cudaMemcpyHostToDevice, st_),
                    "expert copy");
            ck_cuda(cudaEventRecord(stage_ev_[r], st_), "event");
            ++stats_.expert_loads;
        }
        stamp_[s] = call_;
        lru_.splice(lru_.end(), lru_, lru_pos_[s]);
        slots_h_[p] = pool_ + uint64_t(s) * SLOT;
    }
}

void Engine::mixer_gdp(const Block& b, int T) {
    const GdpW& g = gdp_[b.gdp];
    mv(g.proj, xn_, E, proj_, GPROJ, T, st_);
    gdp_conv(proj_, gdp_hist_ + uint64_t(b.gdp) * 3 * GCONV, g.conv, conv_, T, st_);
    gdp_step(conv_, proj_, g.a_log, g.dt_bias, gdp_S_ + uint64_t(b.gdp) * GH * GK * GV, ao_, T, st_);
    gdp_gate_norm(ao_, proj_, g.o_norm, og_, T, st_);
    mv(g.wo, og_, GO, u_, E, T, st_);
}

void Engine::mixer_attn(const Block& b, int T) {
    const AttnW& a = attn_[b.attn];
    const AttnCache& c = cache_[b.attn];
    mv(a.x8, xn_, E, ax_, AXR, T, st_);
    mv(a.xb, xn_, E, ax_ + AQ + AKV, AXR, T, st_);
    layernorm(xn_, E, a.qn_w, a.qn_b, xq_, E, E, T, IEPS, st_);
    mv(a.qb, xq_, E, qi_, IH * ID, T, st_);
    index_query(qi_, ax_, wi_, T, st_);
    attn_store(ax_, a.kn_w, a.kn_b, c, pos_, T, st_);
    if (pos_ + T > TOPK) {
        index_scores(qi_, wi_, c, pos_, T, scores_, o_.ctx, st_);
        topk(scores_, o_.ctx, pos_, T, sel_, st_);
    }
    attn(ax_, c, sel_, pos_, T, ao_, st_);
    mv(a.wo, ao_, AQ, u_, E, T, st_);
}

void Engine::moe(const Block& b, int T) {
    const MoeW& m = moe_[b.moe_i];
    const BlockW& w = bw_[&b - blocks_.data()];
    read_rms(Rin_, m.sc_read, m.sc_norm, rx_, T, st_);
    read_rms(R_, w.ffn_read, w.ffn_norm, xn_, T, st_);
    mv(m.rx, rx_, E, rl_, RX, T, st_);
    route(rl_, RX, m.bias, ids_, wts_, T, st_);
    const int P = T * K;
    ck_cuda(cudaMemcpyAsync(ids_h_, ids_, P * 4, cudaMemcpyDeviceToHost, st_), "ids");
    ck_cuda(cudaStreamSynchronize(st_), "route");
    ensure_experts(b.moe_i, P);
    ck_cuda(cudaMemcpyAsync(slots_d_, slots_h_, P * sizeof(void*), cudaMemcpyHostToDevice, st_), "slots");
    expert_up(slots_d_, rl_ + NE, RX, h_, P, st_);
    expert_down(slots_d_, h_, y_, P, st_);
    moe_sum(y_, wts_, acc_, T, st_);
    rms(acc_, LAT, m.lat_norm, accn_, LAT, LAT, 1, T, EPS, st_);
    mv(m.up, accn_, LAT, u_, E, T, st_);
    mv(m.sh1, xn_, E, sh_, SH, T, st_);
    sqrelu(sh_, SH, SH, T, st_);
    mv(m.sh2, sh_, SH, u2_, E, T, st_);
    add(u_, E, u2_, E, E, T, st_);
    write(R_, u_, w.ffn_write, w.ffn_retain, T, st_);
}

void Engine::dense(const Block& b, int T) {
    const DenseW& d = dense_[b.dense_i];
    const BlockW& w = bw_[&b - blocks_.data()];
    read_rms(R_, w.ffn_read, w.ffn_norm, xn_, T, st_);
    mv(d.w1, xn_, E, ff_, FD, T, st_);
    sqrelu(ff_, FD, FD, T, st_);
    mv(d.w2, ff_, FD, u_, E, T, st_);
    write(R_, u_, w.ffn_write, w.ffn_retain, T, st_);
}

void Engine::forward(const int32_t* tokens, int T) {
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= V) throw std::runtime_error("token id out of range");
        std::memcpy(emb_h_ + uint64_t(t) * E, emb_ + uint64_t(tokens[t]) * E, E * 2);
    }
    ck_cuda(cudaMemcpyAsync(emb_d_, emb_h_, uint64_t(T) * E * 2, cudaMemcpyHostToDevice, st_), "embed");
    embed(emb_d_, T, R_, st_);
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const Block& b = blocks_[bi];
        const BlockW& w = bw_[bi];
        if (b.mixer != Mixer::None) {
            if (b.moe)
                ck_cuda(cudaMemcpyAsync(Rin_, R_, uint64_t(T) * WR * E * 4, cudaMemcpyDeviceToDevice, st_), "Rin");
            read_rms(R_, w.mix_read, w.mix_norm, xn_, T, st_);
            if (b.mixer == Mixer::Gdp)
                mixer_gdp(b, T);
            else
                mixer_attn(b, T);
            write(R_, u_, w.mix_write, w.mix_retain, T, st_);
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
    if (pos_ + n > o_.ctx) throw std::runtime_error("feed: context full");
    for (auto it = snaps_.begin(); it != snaps_.end();) {
        auto next = std::next(it);
        if (it->second.pos > pos_) drop_snap(it);
        it = next;
    }
    for (int i = 0; i < n; i += o_.chunk) {
        int T = n - i < o_.chunk ? n - i : o_.chunk;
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
