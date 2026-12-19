#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "mg/engine.hpp"
#include "mmg.cuh"
#include "mmq.cuh"
#include "mq5.cuh"
#include "mq6.cuh"

namespace mg {
namespace {

using namespace geo;
using q4::TensorType;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("mg ") + what + ": " + cudaGetErrorString(e));
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t tiled_bytes(TensorType t, int64_t rows, int K) {
    switch (t) {
        case TensorType::Q5_K:
            return q4::tiled_q5k_bytes(rows, K);
        case TensorType::Q6_K:
            return q4::tiled_q6k_bytes(rows, K);
        case TensorType::Q8_0:
            return q4::tiled_q8_bytes(rows, K);
        default:
            throw std::runtime_error(std::string("mg: no kernels for ") + q4::type_name(t));
    }
}

void tile(TensorType t, const uint8_t* src, int64_t rows, int K, uint8_t* dst, cudaStream_t st) {
    switch (t) {
        case TensorType::Q5_K:
            q4::tile_q5k(src, rows, K, dst, st);
            break;
        case TensorType::Q6_K:
            q4::tile_q6k(src, rows, K, dst, st);
            break;
        case TensorType::Q8_0:
            q4::tile_q8(src, rows, K, dst, st);
            break;
        default:
            throw std::runtime_error(std::string("mg: no kernels for ") + q4::type_name(t));
    }
}

constexpr uint64_t kStage = 64ull << 20;  // device staging for a matrix's raw rows

uint64_t mem_available() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    while (f >> key >> kb) {
        if (key == "MemAvailable:") return kb << 10;
        f.ignore(256, '\n');
    }
    throw std::runtime_error("mg: no MemAvailable in /proc/meminfo");
}

}  // namespace

Engine::Engine(const Options& o) : o_(o) {
    if (o_.ring < WIN + MAXQT || o_.ring % 64 != 0)
        throw std::runtime_error("mg: the window ring holds at least WIN + 16 positions, a multiple of 64");
    if (o_.chunk < MAXQT || o_.chunk % 16 != 0 || o_.ffn_rows % 16 != 0 || o_.ffn_rows < 16)
        throw std::runtime_error("mg: chunk and ffn_rows multiples of 16");
    ck(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "stream");
    g_ = std::make_unique<q4::GgufFile>(o_.gguf);
    load();
    alloc_state();
    std::fill(tap_of_, tap_of_ + NL, -1);
    if (!o_.drafter.empty()) {
        q4::DrafterTarget tg;
        ck(cudaHostGetDevicePointer((void**)&tg.embd, embd_pinned_, 0), "mapped embedding");
        tg.embd_type = (int)TensorType::Q8_0;
        tg.embd_row_bytes = (uint64_t)embd_row_;
        tg.head_q8 = head_.w;
        tg.head_rows = head_.rows;
        dr_ = std::make_unique<Drafter>(o_.drafter, tg);
        const std::vector<int>& taps = dr_->tap_layers();
        for (size_t j = 0; j < taps.size(); ++j) {
            if (taps[j] < 0 || taps[j] >= NL) throw std::runtime_error("mg: a drafter tap past the blocks");
            tap_of_[taps[j]] = (int)j;
        }
        taps_ = static_cast<float*>(dalloc((uint64_t)o_.chunk * taps.size() * NE * 4));
    }
    alloc_caches();
    live_ = std::make_unique<m5::Live>();
    t0_ = now_s();
    live_tick(false, 0);
}

Engine::~Engine() {
    dr_.reset();
    for (cudaGraphExec_t g : graphs_)
        if (g != nullptr) cudaGraphExecDestroy(g);
    if (pos_h_) cudaFreeHost(pos_h_);
    for (auto& [id, s] : snaps_) cudaFreeHost(s.host);
    if (embd_pinned_) cudaFreeHost(embd_pinned_);
    for (void* p : hosts_) cudaFreeHost(p);
    if (emb_host_) cudaFreeHost(emb_host_);
    for (void* p : allocs_) cudaFree(p);
    for (int b = 0; b < 2; ++b) {
        if (older_.copied[b]) cudaEventDestroy(older_.copied[b]);
        if (older_.done[b]) cudaEventDestroy(older_.done[b]);
    }
    if (older_.ready) cudaEventDestroy(older_.ready);
    if (older_.copy) cudaStreamDestroy(older_.copy);
    if (st_) cudaStreamDestroy(st_);
}

void* Engine::dalloc(uint64_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    allocs_.push_back(p);
    return p;
}

float* Engine::upload_f32(const std::string& name, int n) {
    const q4::TensorInfo& t = g_->need(name);
    if (t.type != TensorType::F32 || t.elems() != n)
        throw std::runtime_error("mg: " + name + ": expected F32 of " + std::to_string(n));
    float* d = static_cast<float*>(dalloc((uint64_t)n * 4));
    ck(cudaMemcpyAsync(d, g_->data(t), (uint64_t)n * 4, cudaMemcpyHostToDevice, st_), "upload");
    ck(cudaStreamSynchronize(st_), "upload");
    return d;
}

Engine::Mat Engine::upload(const std::vector<std::string>& names, int K) {
    Mat m;
    m.K = K;
    std::vector<const q4::TensorInfo*> ts;
    for (const auto& n : names) {
        const q4::TensorInfo& t = g_->need(n);
        if (t.shape.size() < 2 || t.shape[0] != K)
            throw std::runtime_error("mg: " + n + ": expected K " + std::to_string(K));
        if (!ts.empty() && t.type != ts[0]->type) throw std::runtime_error("mg: " + n + ": parts of mixed formats");
        if (t.shape[1] % 16 != 0) throw std::runtime_error("mg: " + n + ": rows not a multiple of 16");
        ts.push_back(&t);
        m.rows += (int)t.shape[1];
    }
    m.type = ts[0]->type;
    m.w = static_cast<uint8_t*>(dalloc(tiled_bytes(m.type, m.rows, K)));
    const q4::BlockGeom bg = q4::block_geom(m.type);
    const uint64_t row_bytes = (uint64_t)(K / bg.elems) * bg.bytes;
    uint8_t* stage = stage_;
    const int64_t slice = (int64_t)(kStage / row_bytes) / 16 * 16;
    int64_t r0 = 0;
    for (const q4::TensorInfo* t : ts) {
        const int64_t rows = t->shape[1];
        for (int64_t a = 0; a < rows; a += slice) {
            const int64_t n = std::min(slice, rows - a);
            // on the tiling's stream: a copy from pageable memory may return before it lands
            ck(cudaMemcpyAsync(stage, g_->data(*t) + a * row_bytes, n * row_bytes, cudaMemcpyHostToDevice, st_),
               "upload");
            tile(m.type, stage, n, K, m.w + tiled_bytes(m.type, r0 + a, K), st_);
            ck(cudaStreamSynchronize(st_), "tile");
        }
        r0 += rows;
        g_->release(*t);
    }
    return m;
}

void Engine::load() {
    ck(cudaMalloc(&stage_, kStage), "staging");
    load_weights();
    cudaFree(stage_);
    stage_ = nullptr;
}

void Engine::load_weights() {
    const q4::GgufFile& g = *g_;
    if (g.get_string("general.architecture") != "muse-glimmer")
        throw std::runtime_error("mg: not a Muse Glimmer GGUF (general.architecture)");
    auto need = [&](const char* key, int64_t v) {
        if (g.get_int(std::string("muse-glimmer.") + key) != v)
            throw std::runtime_error(std::string("mg: muse-glimmer.") + key + " is not " + std::to_string(v));
    };
    need("block_count", NL);
    need("embedding_length", NE);
    need("feed_forward_length", FF);
    need("attention.head_count", QH);
    need("attention.head_count_kv", KVH);
    need("attention.key_length", HD);
    need("attention.value_length", HD);
    need("attention.sliding_window", WIN);
    const std::vector<int64_t> pat = g.get_ints("muse-glimmer.attention.sliding_window_pattern");
    if ((int)pat.size() != NL) throw std::runtime_error("mg: sliding_window_pattern is not one flag a block");
    for (int l = 0; l < NL; ++l)
        if ((pat[l] != 0) == global(l)) throw std::runtime_error("mg: a block's window flag is not the expected one");
    rope_base_ = (float)g.get_float("muse-glimmer.rope.freq_base");
    logit_scale_ = (float)g.get_float("muse-glimmer.logit_scale");
    softcap_ = (float)g.get_float("muse-glimmer.final_logit_softcapping");
    if (std::fabs(g.get_float("muse-glimmer.attention.layer_norm_rms_epsilon") - EPS) > 1e-9)
        throw std::runtime_error("mg: rms epsilon is not 1e-5");

    const q4::TensorInfo& e = g.need("token_embd.weight");
    if (e.type != TensorType::Q8_0 || e.shape[0] != NE || e.shape[1] != V)
        throw std::runtime_error("mg: token_embd is not Q8_0 [V][NE]");
    embd_row_ = (int64_t)NE / 32 * 34;
    ck(cudaHostAlloc(&embd_pinned_, (uint64_t)V * embd_row_, cudaHostAllocMapped), "pinned embedding");
    std::memcpy(embd_pinned_, g.data(e), (uint64_t)V * embd_row_);
    g.release(e);
    embd_ = embd_pinned_;

    blocks_.resize(NL);
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Block& b = blocks_[l];
        b.qkg = upload({p + "attn_q.weight", p + "attn_k.weight", p + "attn_gate.weight"}, NE);
        b.v = upload({p + "attn_v.weight"}, NE);
        b.o = upload({p + "attn_output.weight"}, QD);
        b.gu = upload({p + "ffn_gate.weight", p + "ffn_up.weight"}, NE);
        b.down = upload({p + "ffn_down.weight"}, FF);
        if (b.qkg.rows != QKG || b.v.rows != KVD || b.o.rows != NE || b.gu.rows != 2 * FF || b.down.rows != NE)
            throw std::runtime_error("mg: block " + std::to_string(l) + " has unexpected shapes");
        b.attn_norm = upload_f32(p + "attn_norm.weight", NE);
        b.post_attn = upload_f32(p + "post_attention_norm.weight", NE);
        b.ffn_norm = upload_f32(p + "ffn_norm.weight", NE);
        b.post_ffn = upload_f32(p + "post_ffw_norm.weight", NE);
        b.qn = upload_f32(p + "attn_q_norm.weight", HD);
        b.kn = upload_f32(p + "attn_k_norm.weight", HD);
    }
    head_ = upload({"output.weight"}, NE);
    if (head_.rows != V) throw std::runtime_error("mg: output head is not V rows");
    out_norm_ = upload_f32("output_norm.weight", NE);
}

void Engine::alloc_state() {
    const int C = o_.chunk, F = o_.ffn_rows;
    ck(cudaMallocHost(&emb_host_, (uint64_t)C * embd_row_), "pinned embedding rows");
    emb_dev_ = static_cast<uint8_t*>(dalloc((uint64_t)C * embd_row_));
    x_ = static_cast<float*>(dalloc((uint64_t)C * NE * 4));
    h_ = static_cast<float*>(dalloc((uint64_t)C * NE * 4));
    qkg_ = static_cast<float*>(dalloc((uint64_t)C * QKG * 4));
    vp_ = static_cast<float*>(dalloc((uint64_t)C * KVD * 4));
    ao_ = static_cast<float*>(dalloc((uint64_t)C * QD * 4));
    gu_ = static_cast<float*>(dalloc((uint64_t)std::max(F, MAXQT) * 2 * FF * 4));
    q16_ = static_cast<__half*>(dalloc((uint64_t)C * QD * 2));
    k16_ = static_cast<__half*>(dalloc((uint64_t)C * KVD * 2));
    v16_ = static_cast<__half*>(dalloc((uint64_t)C * KVD * 2));
    part_ = static_cast<float*>(dalloc(attn_part_floats(C) * 4));
    logits_ = static_cast<float*>(dalloc((uint64_t)MAXQT * V * 4));
    ids_ = static_cast<int32_t*>(dalloc(MAXQT * 4));
    pos_d_ = static_cast<int*>(dalloc(4));
    ck(cudaMallocHost(&pos_h_, 4), "pinned position");
    top_sv_ = static_cast<float*>(dalloc(topk_scratch(MAXQT) * 4));
    top_si_ = static_cast<int32_t*>(dalloc(topk_scratch(MAXQT) * 4));
    top_v_ = static_cast<float*>(dalloc(MAXQT * 32 * 4));
    top_i_ = static_cast<int32_t*>(dalloc(MAXQT * 32 * 4));
    const uint64_t fe = std::max((uint64_t)C * NE, (uint64_t)F * FF);
    if (o_.act8) {
        qfrag_ = static_cast<uint2*>(dalloc(fe));
        qsc_ = static_cast<float2*>(dalloc(fe / 32 * sizeof(float2)));
    } else {
        frag_ = static_cast<uint2*>(dalloc(fe * 2));
    }
    sums_ = static_cast<float*>(dalloc(std::max((uint64_t)C / 16 * NE / 2, (uint64_t)F / 16 * FF / 2) * 4));
    qa_.frag = static_cast<uint4*>(dalloc(q4::qact_frag_bytes(FF)));
    qa_.scale = static_cast<float4*>(dalloc(q4::qact_scale_bytes(FF)));
}

void Engine::alloc_caches() {
    // windowed blocks: a ring of the newest positions
    for (int l = 0; l < NL; ++l) {
        if (global(l)) continue;
        KvLayer& c = blocks_[l].kv;
        c.ring = o_.ring;
        c.k = static_cast<__half*>(dalloc((uint64_t)c.ring * KVD * 2));
        c.v = static_cast<__half*>(dalloc((uint64_t)c.ring * KVD * 2));
    }
    // global blocks: as many of the newest positions in VRAM as leave vram_free_mib free; when that is short of the
    // window, every position in pinned host memory too
    size_t freeb = 0, total = 0;
    ck(cudaMemGetInfo(&freeb, &total), "cudaMemGetInfo");
    const uint64_t per = (uint64_t)(NL / 4) * KVD * 2 * 2;  // a position's K and V over the global blocks
    int64_t room = (int64_t)freeb - o_.vram_free_mib * (1ll << 20);
    // a window longer than VRAM holds: the staging a prompt pass over the older keys borrows comes first
    constexpr int kOlder = 32768;
    const uint64_t older_bytes = 4ull * kOlder * KVD * 2 + 2ull * o_.chunk * QH * (HD + 2) * 4;
    if (room > 0 && room / (int64_t)per < o_.ctx) room -= (int64_t)older_bytes;
    const int64_t cells = room > 0 ? room / (int64_t)per / 64 * 64 : 0;
    vram_cells_ = (int)std::min<int64_t>(o_.ctx, cells);
    if (o_.max_vram_cells > 0) vram_cells_ = std::min(vram_cells_, o_.max_vram_cells);
    const bool spill = vram_cells_ < o_.ctx;
    if (vram_cells_ < (spill ? std::max(o_.chunk, 4096) : MAXQT))
        throw std::runtime_error("mg: no VRAM for the global blocks' caches (" + std::to_string(vram_cells_) +
                                 " positions)");
    if (spill) {
        const uint64_t need = (uint64_t)o_.ctx * per;
        if (mem_available() < need + (4ull << 30))
            throw std::runtime_error("mg: the " + std::to_string(o_.ctx) + "-position window's cache needs " +
                                     std::to_string(need >> 20) + " MiB of pinned RAM with 4 GiB left available");
    }
    for (int l = 0; l < NL; ++l) {
        if (!global(l)) continue;
        KvLayer& c = blocks_[l].kv;
        c.ring = vram_cells_;
        c.k = static_cast<__half*>(dalloc((uint64_t)c.ring * KVD * 2));
        c.v = static_cast<__half*>(dalloc((uint64_t)c.ring * KVD * 2));
        if (!spill) continue;
        for (__half** h : {&c.hk, &c.hv}) {
            void* p = nullptr;
            ck(cudaHostAlloc(&p, (uint64_t)o_.ctx * KVD * 2, cudaHostAllocMapped), "pinned cache");
            hosts_.push_back(p);
            void* d = nullptr;
            ck(cudaHostGetDevicePointer(&d, p, 0), "mapped cache");
            *h = static_cast<__half*>(d);
        }
        host_[l] = {static_cast<__half*>(hosts_[hosts_.size() - 2]), static_cast<__half*>(hosts_.back())};
        c.host_k = host_[l].first, c.host_v = host_[l].second;
    }
    if (!spill) return;
    for (int b = 0; b < 2; ++b) {
        older_.k[b] = static_cast<__half*>(dalloc((uint64_t)kOlder * KVD * 2));
        older_.v[b] = static_cast<__half*>(dalloc((uint64_t)kOlder * KVD * 2));
        ck(cudaEventCreateWithFlags(&older_.copied[b], cudaEventDisableTiming), "event");
        ck(cudaEventCreateWithFlags(&older_.done[b], cudaEventDisableTiming), "event");
    }
    older_.positions = kOlder;
    older_.rows = o_.chunk * QH;
    older_.part = static_cast<float*>(dalloc((uint64_t)older_.rows * (HD + 2) * 4));
    older_.acc = static_cast<float*>(dalloc((uint64_t)older_.rows * (HD + 2) * 4));
    ck(cudaStreamCreateWithFlags(&older_.copy, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreateWithFlags(&older_.ready, cudaEventDisableTiming), "event");
}

void Engine::matmul(const Mat& m, const float* x, int T, float* y, bool swiglu) {
    const int K = m.K;
    if (T <= MAXQT) {
        q4::quantize_act_batch(x, T, K, qa_, nullptr, 1, 0, swiglu, st_);
        switch (m.type) {
            case TensorType::Q5_K:
                q4::mmv_q5k(m.w, m.rows, K, qa_, y, st_);
                break;
            case TensorType::Q6_K:
                q4::mmv_q6k(m.w, m.rows, K, qa_, y, st_);
                break;
            case TensorType::Q8_0:
                q4::mmv_q8(m.w, m.rows, K, qa_, y, st_);
                break;
            default:
                throw std::runtime_error("mg matmul: no kernel");
        }
        return;
    }
    const int nwin = (T + 15) / 16;
    if (o_.act8) {
        q4::prep_q8(x, T, K, swiglu, qfrag_, qsc_, st_);
        switch (m.type) {
            case TensorType::Q5_K:
                q4::mmq_q5k(m.w, m.rows, K, qfrag_, qsc_, nwin, y, st_);
                break;
            case TensorType::Q6_K:
                q4::mmq_q6k(m.w, m.rows, K, qfrag_, qsc_, nwin, y, st_);
                break;
            default:
                throw std::runtime_error("mg matmul: no prompt kernel for the format");
        }
        return;
    }
    if (swiglu)
        prep_h_swiglu(x, T, frag_, st_);
    else
        q4::prep_h(x, T, K, frag_, st_);
    switch (m.type) {
        case TensorType::Q5_K:
            q4::mmh_q5k(m.w, m.rows, K, frag_, nwin, sums_, y, st_);
            break;
        case TensorType::Q6_K:
            q4::mmh_q6k(m.w, m.rows, K, frag_, nwin, y, st_);
            break;
        default:
            throw std::runtime_error("mg matmul: no prompt kernel for the format");
    }
}

double Engine::sync_now() {
    ck(cudaStreamSynchronize(st_), "sync");
    return now_s();
}

void Engine::stage(const int32_t* tokens, int T) {
    if (pos_ + T > o_.ctx) throw std::runtime_error("mg: the session is full (" + std::to_string(o_.ctx) + ")");
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= V) throw std::runtime_error("mg: token id out of range");
        std::memcpy(emb_host_ + (int64_t)t * embd_row_, embd_ + (int64_t)tokens[t] * embd_row_, embd_row_);
    }
    *pos_h_ = pos_;
}

void Engine::ffn(const Block& b, int T) {
    const int step = T <= MAXQT ? T : o_.ffn_rows;
    for (int t0 = 0; t0 < T; t0 += step) {
        const int n = std::min(step, T - t0);
        rms_norm(x_ + (int64_t)t0 * NE, b.ffn_norm, h_, n, NE, EPS, st_);
        matmul(b.gu, h_, n, gu_);
        matmul(b.down, gu_, n, h_, true);
        post_add(x_ + (int64_t)t0 * NE, h_, b.post_ffn, n, NE, POST_EPS, st_);
    }
}

void Engine::block(int l, int T) {
    const Block& b = blocks_[l];
    const bool prof = o_.profile;
    double t = prof ? sync_now() : 0;
    auto lap = [&](double& acc) {
        if (!prof) return;
        const double n = sync_now();
        acc += n - t;
        t = n;
    };
    rms_norm(x_, b.attn_norm, h_, T, NE, EPS, st_);
    probe(h_, (uint64_t)T * NE, l, "attn norm");
    matmul(b.qkg, h_, T, qkg_);
    matmul(b.v, h_, T, vp_);
    probe(qkg_, (uint64_t)T * QKG, l, "q k gate");
    probe(vp_, (uint64_t)T * KVD, l, "v");
    lap(stats_.t_proj);
    qkv_prep(qkg_, vp_, b.qn, b.kn, !global(l), rope_base_, pos_d_, T, q16_, k16_, v16_, st_);
    // a decoding window's splits do not depend on the position (its pass is captured once); a prompt pass's do
    const int splits =
        T <= MAXQT ? (global(l) ? std::min(24, 512 / T) : attn_splits(WIN, T, true)) : attn_splits(pos_, T, !global(l));
    // a pass of a global block that reads keys older than its ring (a prompt pass, or a decoding window run outside
    // the captured graphs): those staged once a pass
    if (global(l) && b.kv.hk != nullptr && (T > MAXQT || graphless_) && pos_ > b.kv.ring - MAXQT)
        attention_staged(q16_, k16_, v16_, b.kv, older_, pos_d_, pos_, T, ao_, st_);
    else
        attention(q16_, k16_, v16_, b.kv, pos_d_, T, !global(l), splits, part_, ao_, st_);
    probe(ao_, (uint64_t)T * QD, l, "attention");
    kv_store(k16_, v16_, b.kv, pos_d_, T, st_);
    gate_mul(ao_, qkg_, T, st_);
    lap(stats_.t_attn);
    matmul(b.o, ao_, T, h_);
    probe(h_, (uint64_t)T * NE, l, "o");
    post_add(x_, h_, b.post_attn, T, NE, POST_EPS, st_);
    probe(x_, (uint64_t)T * NE, l, "post attention");
    lap(stats_.t_proj);
    ffn(b, T);
    probe(x_, (uint64_t)T * NE, l, "ffn");
    lap(stats_.t_ffn);
    if (!o_.dump.empty()) {
        std::vector<float> h((size_t)T * NE);
        ck(cudaMemcpyAsync(h.data(), x_, h.size() * 4, cudaMemcpyDeviceToHost, st_), "dump");
        ck(cudaStreamSynchronize(st_), "dump");
        std::ofstream f(o_.dump + "/blk" + std::to_string(l) + ".f32", std::ios::binary | std::ios::app);
        f.write(reinterpret_cast<const char*>(h.data()), (std::streamsize)h.size() * 4);
    }
    if (taps_ != nullptr && tap_of_[l] >= 0) {
        const uint64_t nt = dr_->tap_layers().size();
        ck(cudaMemcpy2DAsync(taps_ + (uint64_t)tap_of_[l] * NE, nt * NE * 4, x_, (uint64_t)NE * 4, (uint64_t)NE * 4, T,
                             cudaMemcpyDeviceToDevice, st_),
           "taps");
    }
}

void Engine::probe(const float* d, uint64_t n, int l, const char* op) {
    if (o_.dump.empty()) return;
    std::vector<float> h(n);
    ck(cudaMemcpyAsync(h.data(), d, n * 4, cudaMemcpyDeviceToHost, st_), "probe");
    ck(cudaStreamSynchronize(st_), "probe");
    if (l == 0 || l == 6) {
        std::string name = op;
        for (char& c : name)
            if (c == ' ') c = '_';
        std::ofstream f(o_.dump + "/op" + std::to_string(l) + "_" + name + ".f32", std::ios::binary | std::ios::app);
        f.write(reinterpret_cast<const char*>(h.data()), (std::streamsize)n * 4);
    }
    for (uint64_t i = 0; i < n; ++i)
        if (!std::isfinite(h[i])) {
            std::fprintf(stderr, "mg probe: block %d %s: element %llu is %f (pos %d)\n", l, op, (unsigned long long)i,
                         h[i], pos_);
            return;
        }
}

void Engine::context_rows(int row0, int n, int pos0) {
    const uint64_t nt = dr_->tap_layers().size();
    for (int r = 0; r < n; r += Drafter::kMaxRows) {
        const int m = std::min(Drafter::kMaxRows, n - r);
        dr_->context(taps_ + (uint64_t)(row0 + r) * nt * NE, m, pos0 + r, st_);
    }
}

void Engine::draft(int32_t anchor, int32_t* drafts, float* probs) {
    if (!dr_) throw std::runtime_error("mg draft: no drafter");
    dr_->draft(anchor, pos_);
    dr_->read(drafts, probs);
}

void Engine::pass(int T) {
    ck(cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, st_), "position");
    ck(cudaMemcpyAsync(emb_dev_, emb_host_, (uint64_t)T * embd_row_, cudaMemcpyHostToDevice, st_), "embedding rows");
    embed_q8(emb_dev_, embd_row_, T, x_, st_);
    for (int l = 0; l < NL; ++l) block(l, T);
}

void Engine::window(int T) {
    auto run = [&] {
        pass(T);
        head(0, T, nullptr);
        topk32(logits_, T, top_sv_, top_si_, top_v_, top_i_, st_);
    };
    // captured once a size and replayed (the kernels read the position from device memory); not while probing or
    // profiling, which synchronize between ops, nor past the global blocks' VRAM rings: there the older keys are staged
    // by copies the host sizes for the position (each crosses the bus once a window, not once a block of rows)
    graphless_ = older_.positions > 0 && pos_ > vram_cells_ - MAXQT;
    if (o_.profile || !o_.dump.empty() || graphless_) return run();
    cudaGraphExec_t& g = graphs_[T];
    if (g == nullptr) {
        cudaGraph_t gr;
        ck(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "capture");
        run();
        ck(cudaStreamEndCapture(st_, &gr), "capture");
        ck(cudaGraphInstantiate(&g, gr, 0), "instantiate");
        cudaGraphDestroy(gr);
    }
    ck(cudaGraphLaunch(g, st_), "graph");
}

void Engine::head(int row0, int rows, float* host_logits) {
    rms_norm(x_ + (int64_t)row0 * NE, out_norm_, h_, rows, NE, EPS, st_);
    matmul(head_, h_, rows, logits_);
    softcap(logits_, (int64_t)rows * V, logit_scale_, softcap_, st_);
    if (host_logits != nullptr)
        ck(cudaMemcpyAsync(host_logits, logits_, (uint64_t)rows * V * 4, cudaMemcpyDeviceToHost, st_), "logits");
}

int Engine::feed(const int32_t* tokens, int n, float* logits) {
    if (n < 1) throw std::runtime_error("mg feed: no tokens");
    since_prompt_ = 0;
    int done = 0;
    while (done < n) {
        const int T = std::min(o_.chunk, n - done);
        live_tick(true, n - done);
        stage(tokens + done, T);
        pass(T);
        if (dr_) context_rows(0, T, pos_);
        pos_ += T;
        hist_.insert(hist_.end(), tokens + done, tokens + done + T);
        read_ += T;
        done += T;
        if (done == n) head(T - 1, 1, logits);
    }
    int32_t next = 0;
    argmax_rows(logits_, V, 1, ids_, st_);
    ck(cudaMemcpyAsync(&next, ids_, 4, cudaMemcpyDeviceToHost, st_), "argmax");
    ck(cudaStreamSynchronize(st_), "feed");
    live_tick(false, 0);
    return next;
}

void Engine::verify(const int32_t* tokens, int T, float* logits) {
    if (T < 1 || T > MAXQT) throw std::runtime_error("mg verify: 1 to 16 tokens");
    stage(tokens, T);
    window(T);
    span_ = T;
    hist_.insert(hist_.end(), tokens, tokens + T);
    ck(cudaMemcpyAsync(logits, logits_, (uint64_t)T * V * 4, cudaMemcpyDeviceToHost, st_), "logits");
    ck(cudaStreamSynchronize(st_), "verify");
}

void Engine::top_rows(int rows, float* vals, int32_t* ids) {
    topk32(logits_, rows, top_sv_, top_si_, top_v_, top_i_, st_);
    ck(cudaMemcpyAsync(vals, top_v_, (uint64_t)rows * 32 * 4, cudaMemcpyDeviceToHost, st_), "top");
    ck(cudaMemcpyAsync(ids, top_i_, (uint64_t)rows * 32 * 4, cudaMemcpyDeviceToHost, st_), "top");
    ck(cudaStreamSynchronize(st_), "top");
}

void Engine::verify_top(const int32_t* tokens, int T, float* vals, int32_t* ids) {
    if (T < 1 || T > MAXQT) throw std::runtime_error("mg verify: 1 to 16 tokens");
    stage(tokens, T);
    window(T);
    span_ = T;
    hist_.insert(hist_.end(), tokens, tokens + T);
    ck(cudaMemcpyAsync(vals, top_v_, (uint64_t)T * 32 * 4, cudaMemcpyDeviceToHost, st_), "top");
    ck(cudaMemcpyAsync(ids, top_i_, (uint64_t)T * 32 * 4, cudaMemcpyDeviceToHost, st_), "top");
    ck(cudaStreamSynchronize(st_), "verify");
}

void Engine::feed_top(const int32_t* tokens, int n, float* vals, int32_t* ids) {
    feed(tokens, n, nullptr);
    top_rows(1, vals, ids);
}

void Engine::accept(int k) {
    if (k < 0 || k > span_) throw std::runtime_error("mg accept: more than the verification read");
    hist_.resize(hist_.size() - (span_ - k));
    if (dr_ && k > 0) context_rows(0, k, pos_);
    pos_ += k;
    span_ = 0;
    live_tick(false, 0);
}

void Engine::reset() {
    pos_ = 0;
    span_ = 0;
    hist_.clear();
    for (auto& [id, s] : snaps_) cudaFreeHost(s.host);
    snaps_.clear();
}

void Engine::cells_to_host(int l, int a, int b, __half* k, __half* v) {
    const KvLayer& c = blocks_[l].kv;
    if (c.hk != nullptr) {
        ck(cudaStreamSynchronize(st_), "cells to host");
        std::memcpy(k, host_[l].first + (int64_t)a * KVD, (size_t)(b - a) * KVD * 2);
        std::memcpy(v, host_[l].second + (int64_t)a * KVD, (size_t)(b - a) * KVD * 2);
        return;
    }
    for (int p = a; p < b;) {
        const int slot = p % c.ring, n = std::min(b - p, c.ring - slot);
        ck(cudaMemcpyAsync(k + (int64_t)(p - a) * KVD, c.k + (int64_t)slot * KVD, (uint64_t)n * KVD * 2,
                           cudaMemcpyDeviceToHost, st_),
           "cells to host");
        ck(cudaMemcpyAsync(v + (int64_t)(p - a) * KVD, c.v + (int64_t)slot * KVD, (uint64_t)n * KVD * 2,
                           cudaMemcpyDeviceToHost, st_),
           "cells to host");
        p += n;
    }
}

void Engine::cells_from_host(int l, int a, int b, const __half* k, const __half* v) {
    const KvLayer& c = blocks_[l].kv;
    if (c.hk != nullptr) {
        ck(cudaStreamSynchronize(st_), "cells from host");
        std::memcpy(host_[l].first + (int64_t)a * KVD, k, (size_t)(b - a) * KVD * 2);
        std::memcpy(host_[l].second + (int64_t)a * KVD, v, (size_t)(b - a) * KVD * 2);
        return;  // the ring is refilled from the host copy where the session lands (refill_rings)
    }
    for (int p = a; p < b;) {
        const int slot = p % c.ring, n = std::min(b - p, c.ring - slot);
        ck(cudaMemcpyAsync(c.k + (int64_t)slot * KVD, k + (int64_t)(p - a) * KVD, (uint64_t)n * KVD * 2,
                           cudaMemcpyHostToDevice, st_),
           "cells from host");
        ck(cudaMemcpyAsync(c.v + (int64_t)slot * KVD, v + (int64_t)(p - a) * KVD, (uint64_t)n * KVD * 2,
                           cudaMemcpyHostToDevice, st_),
           "cells from host");
        p += n;
    }
}

void Engine::save(int id) {
    auto it = snaps_.find(id);
    if (it != snaps_.end()) {
        cudaFreeHost(it->second.host);
        snaps_.erase(it);
    }
    Snap s;
    s.pos = pos_;
    s.hist = hist_;
    const int n = std::min(pos_, WIN);
    const uint64_t per = (uint64_t)n * KVD;  // halves of K (or V) a windowed block
    if (n > 0) {
        ck(cudaMallocHost(&s.host, per * 2 * 2 * (NL - NL / 4)), "pinned checkpoint");
        int w = 0;
        for (int l = 0; l < NL; ++l) {
            if (global(l)) continue;
            __half* base = s.host + (uint64_t)w * 2 * per;
            cells_to_host(l, pos_ - n, pos_, base, base + per);
            ++w;
        }
        ck(cudaStreamSynchronize(st_), "checkpoint");
    }
    snaps_[id] = std::move(s);
}

void Engine::restore(int id) {
    auto it = snaps_.find(id);
    if (it == snaps_.end()) throw std::runtime_error("mg restore: no checkpoint " + std::to_string(id));
    const Snap& s = it->second;
    const int n = std::min(s.pos, WIN);
    const uint64_t per = (uint64_t)n * KVD;
    int w = 0;
    for (int l = 0; l < NL && n > 0; ++l) {
        if (global(l)) continue;
        const __half* base = s.host + (uint64_t)w * 2 * per;
        cells_from_host(l, s.pos - n, s.pos, base, base + per);
        ++w;
    }
    ck(cudaStreamSynchronize(st_), "restore");
    pos_ = s.pos;
    hist_ = s.hist;
    span_ = 0;
    refill_rings();
}

void Engine::refill_rings() {
    for (int l = 0; l < NL; ++l) {
        const KvLayer& c = blocks_[l].kv;
        if (c.hk == nullptr) continue;
        const int a = std::max(0, pos_ - (c.ring - MAXQT));
        for (int p = a; p < pos_;) {
            const int slot = p % c.ring, n = std::min(pos_ - p, c.ring - slot);
            ck(cudaMemcpyAsync(c.k + (int64_t)slot * KVD, host_[l].first + (int64_t)p * KVD, (uint64_t)n * KVD * 2,
                               cudaMemcpyHostToDevice, st_),
               "refill");
            ck(cudaMemcpyAsync(c.v + (int64_t)slot * KVD, host_[l].second + (int64_t)p * KVD, (uint64_t)n * KVD * 2,
                               cudaMemcpyHostToDevice, st_),
               "refill");
            p += n;
        }
    }
    ck(cudaStreamSynchronize(st_), "refill");
}

uint64_t Engine::state_hash() {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    mix(hist_.data(), hist_.size() * 4);
    std::vector<__half> k((size_t)std::max(pos_, 1) * KVD), v(k.size());
    for (int l = 0; l < NL; ++l) {
        const int a = global(l) ? 0 : std::max(0, pos_ - WIN);
        cells_to_host(l, a, pos_, k.data(), v.data());
        ck(cudaStreamSynchronize(st_), "hash");
        mix(k.data(), (size_t)(pos_ - a) * KVD * 2);
        mix(v.data(), (size_t)(pos_ - a) * KVD * 2);
    }
    return h;
}

void Engine::live_tick(bool busy, int reading) {
    const double now = now_s();
    if (!live_ || (!live_->due(now) && busy == live_busy_)) return;
    live_busy_ = busy;
    m5::LiveState s;
    s.service = "mg";
    s.model = "Muse Glimmer 1.5 30B";
    s.max_ctx = o_.ctx;
    s.pos = pos_;
    s.reading = reading;
    s.busy = busy;
    s.uptime_s = now - t0_;
    s.read = read_;
    s.generated = generated_;
    s.since_prompt = since_prompt_;
    live_->write(s, now);
}

}  // namespace mg
