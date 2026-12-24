#pragma once
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "adapt.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "hcmix.cuh"
#include "mmb.cuh"
#include "mmg.cuh"
#include "mmv.cuh"
#include "moe.cuh"
#include "mq5.cuh"
#include "mq6.cuh"
#include "ops.cuh"
#include "place.hpp"
#include "qsa.cuh"
#include "quant.cuh"
#include "rows.hpp"

namespace q4 {

using namespace geo;
constexpr int MAXT = 16;

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("engine ") + what + ": " + cudaGetErrorString(e));
}

template <class P>
P* dalloc(size_t n) {
    P* p;
    ck(cudaMalloc(&p, n * sizeof(P)), "alloc");
    ck(cudaMemset(p, 0, n * sizeof(P)), "memset");
    return p;
}

struct Weight {
    int type = -1;
    uint8_t* d = nullptr;
    int64_t rows = 0;
    int K = 0;
};

struct Engine::Impl {
    GgufFile f;
    EngineOptions opt;
    struct Layer {
        bool recr = false, ple = false;
        Weight hcan, hcadi, hcaup, hcfn, hcfdi, hcfup;
        Weight qkvz, ba, conv, dt, a, snorm, sout;
        Weight wq, wk, wv, wo, qn, kn, iq, ik, iqn, ikn;
        Weight plek, plev, plenk, plenq, plenc, pleconv;
        MoeWeights moe;
    };
    std::vector<Layer> L;
    ExpertAdapter adapter;
    unsigned long long* decode_routes = nullptr;
    Weight embd, head, ohn, ohd, ohu;
    uint64_t embd_rb = 0;
    const TensorInfo* ple_table = nullptr;
    std::unique_ptr<RowReader> ple_reader;
    uint64_t ple_rb = 0;
    int ple_type = 0;
    std::vector<int64_t> ple_mult, ple_off, ple_vs;
    int64_t eos = 248044;
    int V = 0;
    cudaStream_t st = nullptr, side[2] = {};
    cudaEvent_t forked = nullptr, joined[2] = {};
    cudaEvent_t ev[4] = {};

    QAct qa;
    BAct ba;
    float *bscratch, *res, *loinj, *mixed, *out, *gdo, *qg, *kk, *vv, *iqb, *ikb, *attn, *logits, *ple_e, *ple_k,
        *ple_kn, *ple_qn, *ple_v, *ple_g, *ple_gv, *ple_gvn, *tapbuf, *apart, *amscr;
    int32_t *tok, *amax, *h_n, *h_amax;
    StepRows* rows;
    // pinned staging, two sets so a step never overwrites what the previous one is still copying
    int32_t* h_tok[2];
    StepRows* h_rows[2];
    uint8_t* h_ple[2];
    uint8_t* ple_raw;
    cudaEvent_t staged[2];
    int stage = 0, ple_first = 0;
    // the layers before the first PLE layer, then the rest: the host gathers the PLE rows between
    cudaGraphExec_t graphs[2][2][MAXT + 1][MAXS + 1] = {}, commit_graph = nullptr;
    Recur mode = Recur::Step;
    int slots = 1, window_T = 0, window_active = 1;
    struct Session {
        int position = 0, window_start = 0, window_T = 0, reached = 0;
        std::vector<int32_t> history;
    };
    std::vector<Session> ses;
    // pinned a block at a time as a session grows, so a short one leaves the RAM to the page cache and one that
    // shrinks gives it back
    std::vector<int> host_cells;
    static constexpr int kHostStep = 1 << 16;
    uint8_t* smem = nullptr;
    std::vector<int> caps;
    bool resizable = false;
    uint64_t budget = 0;
    int vram_most = 0;
    uint32_t* hits = nullptr;
    int cap(int sl) const { return caps[sl]; }
    static size_t up256(size_t n) { return (n + 255) / 256 * 256; }
    size_t qsa_layers() const {
        size_t n = 0;
        for (const auto& l : L) n += l.recr ? 0 : 1;
        return n;
    }
    size_t fixed_bytes(int cells) const {
        return cells == 0
                   ? 0
                   : qsa_scratch_bytes(cells) + qsa_layers() * (up256((size_t)(cells / IGROUP + 1) * ID) +
                                                                (cache_pools > 0 ? stage_cache_bytes(cache_pools) : 0));
    }
    size_t ring_bytes(int ring) const { return qsa_layers() * 2 * up256((size_t)ring * AKV * qsa::KVROW); }
    std::vector<int> rings(const std::vector<int>& cells, const std::vector<char>& hot) const {
        const int n = opt.slots;
        int64_t room = (int64_t)budget;
        const uint64_t own = resizable ? state_floats() * sizeof(float) + session_extra : 0;
        for (int sl = 0; sl < n; ++sl)
            room -= (int64_t)(fixed_bytes(cells[sl]) + (cells[sl] > 0 ? ring_bytes(1) + own : 0));
        const int64_t per = (int64_t)(qsa_layers() * 2 * AKV * qsa::KVROW);
        room = std::max<int64_t>(room, 0) / per;
        std::vector<int> want(n), ring(n), order(n);
        for (int sl = 0; sl < n; ++sl) {
            const int least = std::min(cells[sl], Engine::kMinVramCells);
            want[sl] = hot[sl] ? std::min(cells[sl], vram_most) : least;
            if (sl > 0 && opt.aux_vram > 0) want[sl] = std::max(least, std::min(want[sl], opt.aux_vram));
            order[sl] = sl;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return want[a] < want[b]; });
        for (int k = 0; k < n; ++k) {
            const int sl = order[k];
            ring[sl] = (int)std::min<int64_t>(want[sl], room / (n - k));
            room -= ring[sl];
            if (ring[sl] < std::min(cells[sl], Engine::kMinVramCells))
                throw std::runtime_error("engine: no room for the K/V with " + std::to_string(keep_free_mib) +
                                         " MiB of VRAM kept free");
        }
        return ring;
    }
    int keep_free_mib = 0;
    void place(const std::vector<int>& ring) {
        size_t total = 0;
        for (int sl = 0; sl < opt.slots; ++sl) total += caps[sl] > 0 ? fixed_bytes(caps[sl]) + ring_bytes(ring[sl]) : 0;
        smem = total > 0 ? dalloc<uint8_t>(total) : nullptr;
        uint8_t* at = smem;
        for (int sl = 0; sl < opt.slots; ++sl) {
            const bool open = caps[sl] > 0, host = open && (resizable || ring[sl] < caps[sl]);
            // a prompt chunk stores all its cells before its windows' attention reads them
            if (open && ring[sl] < caps[sl] && ring[sl] < kChunk + 2 * MAXT)
                throw std::runtime_error("engine: VRAM cells under a prompt chunk");
            if (host && host_cells.empty()) {
                int dev = 0, direct = 0;
                ck(cudaGetDevice(&dev), "device");
                ck(cudaDeviceGetAttribute(&direct, cudaDevAttrCanUseHostPointerForRegisteredMem, dev), "device");
                if (!direct)
                    throw std::runtime_error("engine: host K/V needs a device that reads registered host memory");
                host_cells.assign(opt.slots, 0);
            }
            QsaScratch sc{};
            if (open) {
                sc = qsa_place(caps[sl], at);
                at += qsa_scratch_bytes(caps[sl]);
            }
            for (size_t il = 0; il < L.size(); ++il) {
                if (L[il].recr) continue;
                QsaSessions& q = qs[il];
                q.sc[sl] = sc;
                q.pooled[sl] = open ? at : nullptr;
                at += open ? up256((size_t)(caps[sl] / IGROUP + 1) * ID) : 0;
                KvCache& c = q.kv[sl];
                const size_t half = open ? up256((size_t)ring[sl] * AKV * qsa::KVROW) : 0;
                c.ring = open ? ring[sl] : 0;
                c.k = open ? at : nullptr;
                c.v = open ? at + half : nullptr;
                at += 2 * half;
                if (host) map_host(c);
                if (open && !host) unmap_host(c);
                q.cpools = cache_pools;
                q.cache[sl] = nullptr;
                q.ctag[sl] = q.cwin[sl] = nullptr;
                if (open && cache_pools > 0) {
                    const size_t all = stage_cache_bytes(cache_pools), tags = up256((size_t)cache_pools * 4);
                    q.cache[sl] = at;
                    q.ctag[sl] = reinterpret_cast<int32_t*>(at + all - 2 * tags);
                    q.cwin[sl] = reinterpret_cast<int32_t*>(at + all - tags);
                    at += all;
                    stage_cache_clear(q, sl, st);
                }
            }
        }
    }
    int span() const { return std::max(opt.max_ctx, opt.aux_ctx); }
    void map_host(KvCache& c) const {
        if (c.hk != nullptr) return;
        const size_t bytes = (size_t)span() * AKV * qsa::KVROW;
        for (uint8_t** hp : {&c.hk, &c.hv}) {
            void* h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (h == MAP_FAILED) throw std::runtime_error("engine: no address space for the host K/V");
            *hp = static_cast<uint8_t*>(h);
        }
    }
    void unmap_host(KvCache& c) const {
        for (uint8_t** hp : {&c.hk, &c.hv})
            if (*hp != nullptr) {
                munmap(*hp, (size_t)span() * AKV * qsa::KVROW);
                *hp = nullptr;
            }
    }
    void host_need(int sl, int cells) {
        if (host_cells.empty()) return;
        const size_t rb = (size_t)AKV * qsa::KVROW;
        while (host_cells[sl] < cells) {
            const int b = host_cells[sl], e = std::min(span(), b + kHostStep);
            for (auto& q : qs)
                if (q.kv[sl].hk != nullptr)
                    for (uint8_t* h : {q.kv[sl].hk, q.kv[sl].hv})
                        ck(cudaHostRegister(h + b * rb, (size_t)(e - b) * rb, cudaHostRegisterMapped), "pinned K/V");
            host_cells[sl] = e;
        }
    }
    // split where a host copy's pinned blocks meet: each block is registered alone, and a copy may not span two
    void copy_cells(uint8_t* to, int ring_to, const uint8_t* from, int ring_from, int lo, int hi, cudaStream_t s) {
        const size_t rb = (size_t)AKV * qsa::KVROW;
        while (lo < hi) {
            int m = std::min(hi - lo, kHostStep - lo % kHostStep);
            if (ring_to > 0) m = std::min(m, ring_to - lo % ring_to);
            if (ring_from > 0) m = std::min(m, ring_from - lo % ring_from);
            const size_t at = (size_t)(ring_to > 0 ? lo % ring_to : lo),
                         af = (size_t)(ring_from > 0 ? lo % ring_from : lo);
            ck(cudaMemcpyAsync(to + at * rb, from + af * rb, m * rb, cudaMemcpyDefault, s), "cell copy");
            lo += m;
        }
    }
    void host_free(int sl, int keep) {
        if (host_cells.empty()) return;
        const size_t rb = (size_t)AKV * qsa::KVROW;
        const int to = (keep + kHostStep - 1) / kHostStep * kHostStep;
        while (host_cells[sl] > to) {
            const int b = (host_cells[sl] - 1) / kHostStep * kHostStep;
            for (auto& q : qs)
                if (q.kv[sl].hk != nullptr)
                    for (uint8_t* h : {q.kv[sl].hk, q.kv[sl].hv}) {
                        ck(cudaHostUnregister(h + b * rb), "unpin K/V");
                        madvise(h + b * rb, (size_t)(host_cells[sl] - b) * rb, MADV_DONTNEED);
                    }
            host_cells[sl] = b;
        }
    }
    void drop_graphs() {
        for (auto& by_mode : graphs)
            for (auto& by_part : by_mode)
                for (auto& by_rows : by_part)
                    for (auto& g : by_rows)
                        if (g != nullptr) {
                            cudaGraphExecDestroy(g);
                            g = nullptr;
                        }
        for (auto& g : chunk_graph)
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        if (commit_graph != nullptr) cudaGraphExecDestroy(commit_graph);
        commit_graph = nullptr;
    }
    // a checkpoint's recurrent states (about 63 MiB) in pinned host memory, not in the VRAM kept free; the buffers of
    // dropped ones are kept for the next (pinning them is slow)
    struct Checkpoint {
        int position = 0;
        std::vector<int32_t> history;
        float* buf = nullptr;
    };
    std::map<std::pair<int, int>, Checkpoint> ckpt;
    std::vector<float*> spare_ckpt;
    float *topv = nullptr, *topscr = nullptr, *h_topv = nullptr;
    int32_t *topi = nullptr, *h_topi = nullptr;

    std::vector<std::pair<float*, size_t>> state_of(int sl) {
        if (state_mem[sl] == nullptr) throw std::runtime_error("engine: the session is closed");
        std::vector<std::pair<float*, size_t>> v;
        for (size_t il = 0; il < L.size(); ++il)
            if (L[il].recr) {
                v.emplace_back(conv_state[il].p[sl], (size_t)3 * QKV);
                v.emplace_back(S[il].p[sl], (size_t)VH * HD * HD);
            } else {
                v.emplace_back(qs[il].ring[sl], (size_t)qsa::RING * ID);
            }
        v.emplace_back(ple_hist.p[sl], (size_t)9 * HCD);
        return v;
    }
    std::vector<float*> state_mem;
    size_t state_floats() const {
        size_t n = 9 * HCD;
        for (const auto& l : L) n += l.recr ? 3 * QKV + (size_t)VH * HD * HD : 0;
        return n;
    }
    void state_place(int sl, float* mem) {
        state_mem[sl] = mem;
        for (size_t il = 0; il < L.size(); ++il) {
            if (!L[il].recr) continue;
            conv_state[il].p[sl] = mem;
            S[il].p[sl] = mem != nullptr ? mem + 3 * QKV : nullptr;
            mem = mem != nullptr ? mem + 3 * QKV + (size_t)VH * HD * HD : nullptr;
        }
        ple_hist.p[sl] = mem;
    }
    uint64_t session_extra = 0;
    int cache_pools = 0;
    size_t ckpt_floats(int sl) {
        size_t n = 0;
        for (auto [p, k] : state_of(sl)) n += k;
        return n;
    }
    void copy_state(int sl, float* buf, bool out) {
        size_t at = 0;
        for (auto [p, n] : state_of(sl)) {
            ck(cudaMemcpyAsync(out ? buf + at : p, out ? p : buf + at, n * sizeof(float), cudaMemcpyDefault, st),
               "checkpoint");
            at += n;
        }
    }
    std::vector<int> tap_slot;
    MoeScratch ms;
    HcScratch hcs;
    // a window's inputs stay until the next step, for a commit
    std::vector<float*> qkvz, convout, bab;
    std::vector<SlotPtrs> conv_state, S;
    SlotPtrs ple_hist;
    std::vector<QsaSessions> qs;
    static constexpr int CW = Engine::kChunk / MAXT;
    int32_t* tok_c = nullptr;
    StepRows* rows_c = nullptr;
    uint8_t* ple_raw_c = nullptr;
    // the next chunk is staged while the one before runs
    struct ChunkStage {
        int32_t* tok = nullptr;
        StepRows *rows = nullptr, *all = nullptr;
        uint8_t* ple = nullptr;
        cudaEvent_t copied = nullptr;
    } cs[2];
    int cstage = 0;
    float *res_c, *mixed_c, *loinj_c, *moey_c, *ple_c, *tap_c;
    float *qkvz_c, *convout_c, *bab_c, *gdo_c, *proj_c, *qg_c, *kk_c, *vv_c, *iqb_c, *ikb_c, *attn_c, *bscr_c;
    uint2* xh;
    float* q5sums;
    uint4* xb_f;
    StepRows* rows_all = nullptr;
    HcChunkScratch hcc;
    MoeChunk mc;
    struct ChunkBufs {
        int32_t* tok;
        StepRows *rows, *all;
        uint8_t* ple_raw;
        float *res, *mixed, *loinj, *moey, *ple, *tap;
    } cb{};
    int group_cap = 1;
    std::vector<int> group_at = {0};
    uint8_t* staging = nullptr;
    cudaStream_t copy_st = nullptr;
    cudaEvent_t stage_free = nullptr, stage_ready = nullptr;
    // one group is staged while the other runs
    struct GroupStage {
        std::vector<ChunkStage> chunks;
        uint8_t* ple = nullptr;
        cudaEvent_t copied = nullptr;
    } group_stage[2];
    int group_next = 0;
    cudaGraphExec_t chunk_graph[Engine::kChunk / MAXT + 1] = {};

    explicit Impl(const EngineOptions& o) : f(o.gguf), opt(o) {}

    std::vector<ExpertRow> expert_homes() {
        if (opt.expert_vram_mib <= 0) return {};
        const bool nl = f.need("blk.0.ffn_gate_exps.weight").type == TensorType::IQ4_NL;
        const int64_t n = ((int64_t)opt.expert_vram_mib << 20) / (int64_t)moe_expert_bytes(nl);
        if (n >= (int64_t)L.size() * kExperts) return {};
        return place_experts((int)L.size(), n, opt.expert_profile);
    }

    Weight load(const std::string& name) {
        const TensorInfo& t = f.need(name);
        Weight w;
        w.type = (int)t.type;
        w.K = (int)t.shape[0];
        w.rows = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) w.rows *= t.shape[i];
        uint8_t* raw = dalloc<uint8_t>(t.bytes);
        ck(cudaMemcpy(raw, f.data(t), t.bytes, cudaMemcpyHostToDevice), name.c_str());
        f.release(t);
        if (int8_input(w)) {
            const uint64_t bytes = t.type == TensorType::IQ4_XS   ? tiled_iq4xs_bytes(w.rows, w.K)
                                   : t.type == TensorType::IQ4_NL ? tiled_iq4nl_bytes(w.rows, w.K)
                                   : t.type == TensorType::Q5_K   ? tiled_q5k_bytes(w.rows, w.K)
                                                                  : tiled_q6k_bytes(w.rows, w.K);
            w.d = dalloc<uint8_t>(bytes);
            if (t.type == TensorType::IQ4_XS)
                tile_iq4xs(raw, w.rows, w.K, w.d, st);
            else if (t.type == TensorType::IQ4_NL)
                tile_iq4nl(raw, w.rows, w.K, w.d, st);
            else if (t.type == TensorType::Q5_K)
                tile_q5k(raw, w.rows, w.K, w.d, st);
            else
                tile_q6k(raw, w.rows, w.K, w.d, st);
            ck(cudaStreamSynchronize(st), "tile");
            cudaFree(raw);
        } else if (t.type == TensorType::BF16 || t.type == TensorType::F32) {
            w.d = raw;
        } else {
            throw std::runtime_error("engine: " + name +
                                     " has a type the fast path does not read: " + type_name(t.type));
        }
        return w;
    }

    const float* f32(const Weight& w) const { return reinterpret_cast<const float*>(w.d); }

    static bool int8_input(const Weight& w) {
        return w.type == (int)TensorType::IQ4_XS || w.type == (int)TensorType::IQ4_NL ||
               w.type == (int)TensorType::Q5_K || w.type == (int)TensorType::Q6_K;
    }
    static bool four_bit(const Weight& w) {
        return w.type == (int)TensorType::IQ4_XS || w.type == (int)TensorType::IQ4_NL;
    }
    void prep(const Weight& w, const float* x, int T, cudaStream_t s) {
        if (int8_input(w))
            quantize_act(x, T, w.K, qa, s);
        else if (w.type == (int)TensorType::BF16)
            prep_bf16(x, T, w.K, ba, s);
        else
            throw std::runtime_error("engine: matmul on an unsupported type");
    }
    void apply(const Weight& w, float* y, cudaStream_t s) {
        if (w.type == (int)TensorType::IQ4_XS)
            mmv_iq4xs(w.d, w.rows, w.K, qa, y, s);
        else if (w.type == (int)TensorType::IQ4_NL)
            mmv_iq4nl(w.d, w.rows, w.K, qa, y, s);
        else if (w.type == (int)TensorType::Q5_K)
            mmv_q5k(w.d, w.rows, w.K, qa, y, s);
        else if (w.type == (int)TensorType::Q6_K)
            mmv_q6k(w.d, w.rows, w.K, qa, y, s);
        else
            mmv_bf16(reinterpret_cast<const uint16_t*>(w.d), w.rows, w.K, ba, y, bscratch, s);
    }
    void fork() {
        ck(cudaEventRecord(forked, st), "fork");
        for (cudaStream_t s : side) ck(cudaStreamWaitEvent(s, forked), "fork");
    }
    void join() {
        for (int i = 0; i < 2; ++i) {
            ck(cudaEventRecord(joined[i], side[i]), "join");
            ck(cudaStreamWaitEvent(st, joined[i]), "join");
        }
    }
    void matmul(const Weight& w, const float* x, int T, float* y) {
        prep(w, x, T, st);
        apply(w, y, st);
    }

    void hc(const Weight& norm, const Weight& down, const Weight& up, int T, const Weight* proj = nullptr,
            int inj_stride = 0, int moe_inj_stride = 0, const void* next = nullptr, size_t next_bytes = 0) {
        if (down.type != (int)TensorType::BF16 || up.type != (int)TensorType::BF16)
            throw std::runtime_error("engine: hyper-connection matrices must be BF16");
        HcProj p;
        if (proj != nullptr)
            p = HcProj{
                proj->d, proj->K, qa.frag, qa.scale, loinj + LR, inj_stride, proj->type == (int)TensorType::IQ4_NL};
        const HcMoeSum m{ms.down, ms.topw, ms.slot_of, ms.shw, ms.count, loinj + LR, moe_inj_stride};
        hc_mix(res, f32(norm), reinterpret_cast<const uint16_t*>(down.d), (int)down.rows,
               reinterpret_cast<const uint16_t*>(up.d), T, hcs, loinj, mixed, proj ? &p : nullptr,
               moe_inj_stride > 0 ? &m : nullptr, next, std::min(next_bytes, kHcNext), st);
    }
    static size_t wbytes(const Weight& w) {
        const BlockGeom g = block_geom((TensorType)w.type);
        return g.elems > 0 ? (size_t)(w.rows * (w.K / g.elems) * g.bytes) : 0;
    }
    // bytes of the next op's weights a mix brings into L2 while it waits on its barriers (4 MB measured best: 0, 4
    // and 8 MB on the code, e01 and e08 replays, 1% faster rounds at 4 or 8)
    static constexpr size_t kHcNext = 4u << 20;

    void ple_gather(const StepRows& R, int T, uint8_t* raw) {
        ple_rows(R, T, raw);
        ck(cudaMemcpyAsync(ple_raw, raw, (size_t)T * 16 * ple_rb, cudaMemcpyHostToDevice, st), "ple upload");
    }
    // a token before the last end token reads as the end token, so only the end token's place among the two matters
    template <class X>
    void ngram_rows(const X& x, int n, uint64_t* idx) const {
        const uint64_t e = (uint64_t)eos;
        const uint64_t tk[3] = {(uint64_t)x(n - 1), n >= 2 ? (uint64_t)x(n - 2) : e,
                                n >= 3 && x(n - 2) != eos ? (uint64_t)x(n - 3) : e};
        for (int ng = 2; ng <= 3; ++ng) {
            uint64_t mixed_id = tk[0] * (uint64_t)ple_mult[0];
            for (int p = 1; p < ng; ++p) mixed_id ^= tk[p] * (uint64_t)ple_mult[p];
            for (int hh = 0; hh < 8; ++hh) {
                const int head = (ng - 2) * 8 + hh;
                idx[head] = mixed_id % (uint64_t)ple_vs[head] + (uint64_t)ple_off[head];
            }
        }
    }
    // read from the file all at once, so those not in the page cache load together
    void ple_rows(const StepRows& R, int T, uint8_t* raw) {
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t idx[MAXT * 16];
        for (int t = 0; t < T; ++t) {
            const std::vector<int32_t>& h = ses[R.rslot[t]].history;
            ngram_rows([&](int i) { return h[i]; }, R.rpos[t] + 1, idx + t * 16);
        }
        ple_reader->read(idx, T * 16, raw);
        ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void ple_prefetch(int sl, const int32_t* tokens, int n) {
        if (ple_table == nullptr) return;
        if (sl >= (int)ses.size()) throw std::runtime_error("engine: the session is not open");
        const std::vector<int32_t>& h = ses[sl].history;
        const int hn = (int)h.size();
        const auto x = [&](int i) { return i < hn ? h[i] : tokens[i - hn]; };
        uint64_t idx[MAXT * 16];
        n = std::min(n, MAXT);
        for (int t = 0; t < n; ++t) ngram_rows(x, hn + t + 1, idx + t * 16);
        ple_reader->prefetch(idx, n * 16);
    }

    void chunk_window(int w) {
        res = res_c + (size_t)w * MAXT * HCD;
        mixed = mixed_c + (size_t)w * MAXT * NE;
        loinj = loinj_c + (size_t)w * MAXT * 512;
        ple_e = ple_c + (size_t)w * MAXT * NE;
        rows = rows_c + w;
    }
    void chunk_fp16(const float* x, int K, int C) { prep_h(x, C, K, xh, st); }
    void chunk_apply(const Weight& w, float* y, int C) {
        if (w.type == (int)TensorType::IQ4_XS)
            mmh_iq4xs(w.d, w.rows, w.K, xh, C / MAXT, y, st);
        else if (w.type == (int)TensorType::IQ4_NL)
            mmh_iq4nl(w.d, w.rows, w.K, xh, C / MAXT, y, st);
        else if (w.type == (int)TensorType::Q5_K)
            mmh_q5k(w.d, w.rows, w.K, xh, C / MAXT, q5sums, y, st);
        else if (w.type == (int)TensorType::BF16)
            mmg_bf16(reinterpret_cast<const uint16_t*>(w.d), w.rows, w.K, xb_f, C / MAXT, y, bscr_c, st);
        else
            throw std::runtime_error("engine: a chunk matmul on an unsupported type");
    }
    void chunk_gdn(Layer& l, int il, int C) {
        chunk_fp16(mixed_c, NE, C);
        prep_bf16_chunk(mixed_c, C / MAXT, NE, xb_f, st);
        chunk_apply(l.qkvz, qkvz_c, C);
        chunk_apply(l.ba, bab_c, C);
        op_gdn_conv_chunk(qkvz_c, conv_state[il], f32(l.conv), convout_c, rows_all, C, slots, st);
        op_gdn_step(convout_c, bab_c, f32(l.dt), f32(l.a), S[il], gdo_c, Recur::Step, rows_all, slots, st);
        op_gdn_norm(gdo_c, qkvz_c, f32(l.snorm), C, st);
        chunk_fp16(gdo_c, VH * HD, C);
        chunk_apply(l.sout, proj_c, C);
    }
    void chunk_qsa(Layer& l, int il, int C) {
        chunk_fp16(mixed_c, NE, C);
        prep_bf16_chunk(mixed_c, C / MAXT, NE, xb_f, st);
        chunk_apply(l.wq, qg_c, C);
        chunk_apply(l.wk, kk_c, C);
        chunk_apply(l.wv, vv_c, C);
        chunk_apply(l.iq, iqb_c, C);
        chunk_apply(l.ik, ikb_c, C);
        // the whole chunk's cells at once: a window's attention reads only cells up to its own positions
        op_rms_heads(kk_c, AKV * AD, AD, AD, AKV, f32(l.kn), C, st);
        op_rope(kk_c, AKV * AD, AD, AKV, rows_all, C, st);
        op_store_kv(kk_c, vv_c, qs[il], rows_all, C, st);
        op_rms_heads(iqb_c, IH * ID, ID, ID, IH, f32(l.iqn), C, st);
        op_rope(iqb_c, IH * ID, ID, IH, rows_all, C, st);
        op_rms_heads(qg_c, AH * 2 * AD, 2 * AD, AD, AH, f32(l.qn), C, st);
        op_rope(qg_c, AH * 2 * AD, 2 * AD, AH, rows_all, C, st);
        for (int w = 0; w < C / MAXT; ++w) {
            const StepRows* R = rows_c + w;
            const size_t t0 = (size_t)w * MAXT;
            op_pool_keys(ikb_c + t0 * ID, f32(l.ikn), qs[il], R, MAXT, st);
            op_qsa_select(iqb_c + t0 * IH * ID, qs[il], R, MAXT, slots, st);
            op_attention(qg_c + t0 * AH * 2 * AD, qs[il], R, MAXT, slots, MAXT, apart, attn_c + t0 * AH * AD, st,
                         false);
        }
        chunk_fp16(attn_c, AH * AD, C);
        chunk_apply(l.wo, proj_c, C);
    }
    void chunk_body(int C) {
        float *r0 = res, *m0 = mixed, *l0 = loinj, *p0 = ple_e;
        StepRows* s0 = rows;
        chunk_begin(C);
        for (int il = 0; il < (int)L.size(); ++il) {
            chunk_to_experts(il, C);
            moe_forward_chunk(L[il].moe, mixed_c, C, mc, moey_c, st);
        }
        chunk_end(C);
        res = r0, mixed = m0, loinj = l0, ple_e = p0, rows = s0;
    }
    void chunk_begin(int C) {
        op_embed(embd.d, embd.type, embd_rb, tok_c, C, res_c, st);
        if (ple_table != nullptr) op_ple_rows(ple_raw_c, ple_rb, ple_type, C, ple_c, st);
    }
    void chunk_to_experts(int il, int C) {
        const int cw = C / MAXT, ntap = (int)opt.taps.size();
        Layer& l = L[il];
        if (il > 0) op_hc_combine(res_c, moey_c, loinj_c + LR, (int)L[il - 1].hcfdi.rows, C, st);
        if (l.ple)
            for (int w = 0; w < cw; ++w) {
                chunk_window(w);
                ple(l, MAXT);
            }
        hc_mix_chunk(res_c, f32(l.hcan), reinterpret_cast<const uint16_t*>(l.hcadi.d), (int)l.hcadi.rows,
                     reinterpret_cast<const uint16_t*>(l.hcaup.d), C, hcc, loinj_c, mixed_c, st);
        if (tap_slot[il] >= 0)
            ck(cudaMemcpy2DAsync(tap_c + (size_t)tap_slot[il] * NE, ntap * NE * sizeof(float), mixed_c,
                                 NE * sizeof(float), NE * sizeof(float), C, cudaMemcpyDeviceToDevice, st),
               "tap");
        if (l.recr)
            chunk_gdn(l, il, C);
        else
            chunk_qsa(l, il, C);
        op_hc_combine(res_c, proj_c, loinj_c + LR, (int)l.hcadi.rows, C, st);
        hc_mix_chunk(res_c, f32(l.hcfn), reinterpret_cast<const uint16_t*>(l.hcfdi.d), (int)l.hcfdi.rows,
                     reinterpret_cast<const uint16_t*>(l.hcfup.d), C, hcc, loinj_c, mixed_c, st);
    }
    // the whole-chunk mixes leave each token's inject logits at a stride of the matrix's rows
    void chunk_end(int C) {
        const int cw = C / MAXT;
        chunk_window(cw - 1);
        const int fr = (int)L.back().hcfdi.rows;
        op_hc_combine(res, moey_c + (size_t)(cw - 1) * MAXT * NE, loinj_c + (size_t)(cw - 1) * MAXT * fr + LR, fr, MAXT,
                      st);
        hc(ohn, ohd, ohu, MAXT);
        matmul(head, mixed, MAXT, logits);
    }
    void stage_chunk(ChunkStage& c, int sl, int pos, const int32_t* tokens, int C);
    void upload_chunk(const ChunkStage& c, int C, const uint8_t* ple);
    void use_chunk(int k);
    void group_body();
    void group_rows(int sl, const int32_t* tokens, int n, uint8_t* raw);
    void group(int sl, const int32_t* tokens, int n);

    void chunk(int sl, const int32_t* tokens, int C) {
        if (mode == Recur::Verify) throw std::runtime_error("engine: accept() the verified window before a prefill");
        if (C < MAXT || C > Engine::kChunk || C % MAXT != 0)
            throw std::runtime_error("engine: a chunk is a multiple of 16 tokens, up to kChunk");
        Session& se = ses[sl];
        if (se.position + C > cap(sl)) throw std::runtime_error("engine: past the session's cells");
        host_need(sl, se.position + C);
        ChunkStage& c = cs[cstage];
        cstage ^= 1;
        ck(cudaEventSynchronize(c.copied), "chunk staging");
        se.window_start = se.position;
        se.history.insert(se.history.end(), tokens, tokens + C);
        stage_chunk(c, sl, se.position, tokens, C);
        for (int w = 0; w < C / MAXT && ple_table != nullptr; ++w)
            ple_rows(c.rows[w], MAXT, c.ple + (size_t)w * MAXT * 16 * ple_rb);
        use_chunk(0);
        upload_chunk(c, C, c.ple);
        ck(cudaEventRecord(c.copied, st), "chunk staging");
        cudaGraphExec_t& graph = chunk_graph[C / MAXT];
        if (graph == nullptr) {
            cudaGraph_t g;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            chunk_body(C);
            ck(cudaStreamEndCapture(st, &g), "end capture");
            ck(cudaGraphInstantiate(&graph, g, 0), "instantiate");
            cudaGraphDestroy(g);
        }
        ck(cudaGraphLaunch(graph, st), "chunk");
        mode = Recur::Step;
        window_T = MAXT;
        se.position += C;
        se.reached = std::max(se.reached, se.position);
    }

    void ple(Layer& l, int T) {
        matmul(l.plek, ple_e, T, ple_k);
        matmul(l.plev, ple_e, T, ple_v);
        op_rms_group(ple_k, f32(l.plenk), ple_kn, NE, HC, T, st);
        op_rms_group(res, f32(l.plenq), ple_qn, NE, HC, T, st);
        op_ple_gate(ple_kn, ple_qn, ple_g, T, st);
        op_ple_gated(ple_g, ple_v, ple_gv, T, st);
        op_rms_group(ple_gv, f32(l.plenc), ple_gvn, NE, HC, T, st);
        op_ple_conv(ple_gv, ple_gvn, ple_hist, reinterpret_cast<const uint16_t*>(l.pleconv.d), res, mode, rows, slots,
                    st);
    }

    void gdn(Layer& l, int il, int T) {
        fork();
        prep(l.ba, mixed, T, side[0]);
        apply(l.ba, bab[il], side[0]);
        matmul(l.qkvz, mixed, T, qkvz[il]);
        op_gdn_conv(qkvz[il], conv_state[il], f32(l.conv), convout[il], mode, rows, slots, st);
        join();
        op_gdn_step(convout[il], bab[il], f32(l.dt), f32(l.a), S[il], gdo, mode, rows, slots, st);
        op_gdn_norm(gdo, qkvz[il], f32(l.snorm), T, st);
        prep(l.sout, gdo, T, st);  // the output projection runs inside the next mix
    }

    void qsa(Layer& l, int il, int T) {
        const cudaStream_t s1 = side[0], s2 = side[1];
        prep(l.wq, mixed, T, st);
        prep(l.iq, mixed, T, st);
        fork();
        apply(l.wk, kk, s1);
        apply(l.wv, vv, s1);
        op_rms_heads(kk, AKV * AD, AD, AD, AKV, f32(l.kn), T, s1);
        op_rope(kk, AKV * AD, AD, AKV, rows, T, s1);
        op_store_kv(kk, vv, qs[il], rows, T, s1);
        apply(l.iq, iqb, s2);
        apply(l.ik, ikb, s2);
        op_rms_heads(iqb, IH * ID, ID, ID, IH, f32(l.iqn), T, s2);
        op_rope(iqb, IH * ID, ID, IH, rows, T, s2);
        op_pool_keys(ikb, f32(l.ikn), qs[il], rows, T, s2);
        op_qsa_select(iqb, qs[il], rows, T, slots, s2);
        apply(l.wq, qg, st);
        op_rms_heads(qg, AH * 2 * AD, 2 * AD, AD, AH, f32(l.qn), T, st);
        op_rope(qg, AH * 2 * AD, 2 * AD, AH, rows, T, st);
        join();
        op_attention(qg, qs[il], rows, T, slots, (T + window_active - 1) / window_active, apart, attn, st,
                     !opt.row_attention);
        prep(l.wo, attn, T, st);  // the output projection runs inside the next mix
    }

    void run(const int32_t* const* tokens, const int* Ts, Recur m) {
        if (mode == Recur::Verify)
            throw std::runtime_error("engine: accept() the verified window before the next step");
        int T = 0;
        for (int sl = 0; sl < MAXS; ++sl) {
            if (Ts[sl] < 0 || (sl >= slots && Ts[sl] != 0)) throw std::runtime_error("engine: no such session");
            if (ses.size() > (size_t)sl && ses[sl].position + Ts[sl] > cap(sl))
                throw std::runtime_error("engine: past the session's cells");
            if (Ts[sl] > 0) host_need(sl, ses[sl].position + Ts[sl]);
            T += Ts[sl];
        }
        if (T < 1 || T > MAXT) throw std::runtime_error("engine: 1 to 16 rows a step");
        mode = m;
        window_T = T;
        const int sg = stage;
        stage ^= 1;
        ck(cudaEventSynchronize(staged[sg]), "staging");
        StepRows& R = *h_rows[sg];
        for (int sl = 0, r = 0; sl < MAXS; ++sl) {
            R.r0[sl] = r, R.T[sl] = Ts[sl], R.n[sl] = 0, R.ahead[sl] = 0;
            R.pos[sl] = sl < slots ? ses[sl].position : 0;
            for (int t = 0; t < Ts[sl]; ++t, ++r) {
                R.rpos[r] = R.pos[sl] + t, R.rslot[r] = sl;
                h_tok[sg][r] = tokens[sl][t];
            }
            if (sl < slots && Ts[sl] > 0) {
                Session& se = ses[sl];
                se.window_start = se.position;
                se.window_T = Ts[sl];
                se.history.insert(se.history.end(), tokens[sl], tokens[sl] + Ts[sl]);
            }
        }
        ck(cudaMemcpyAsync(tok, h_tok[sg], T * sizeof(int32_t), cudaMemcpyHostToDevice, st), "tokens");
        ck(cudaMemcpyAsync(rows, h_rows[sg], sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
        const int mi = m == Recur::Verify ? 1 : 0;
        int active = 0;
        for (int sl = 0; sl < MAXS; ++sl) active += Ts[sl] > 0;
        build(mi, T, active);
        ck(cudaEventRecord(ev[0], st), "event");
        ck(cudaGraphLaunch(graphs[mi][0][T][active], st), "launch");
        ck(cudaEventRecord(ev[1], st), "event");
        if (ple_table != nullptr) ple_gather(R, T, h_ple[sg]);
        ck(cudaEventRecord(staged[sg], st), "event");
        ck(cudaEventRecord(ev[2], st), "event");
        ck(cudaGraphLaunch(graphs[mi][1][T][active], st), "launch");
        ck(cudaEventRecord(ev[3], st), "event");
        for (int sl = 0; sl < slots; ++sl) {
            ses[sl].position += Ts[sl];
            ses[sl].reached = std::max(ses[sl].reached, ses[sl].position);
        }
    }
    // the attention's tiles are sized for the rows a session has, so a graph each for the active sessions too
    void build(int mi, int T, int active) {
        const Recur keep = mode;
        mode = mi == 1 ? Recur::Verify : Recur::Step;
        window_active = active;
        for (int part = 0; part < 2; ++part)
            if (graphs[mi][part][T][active] == nullptr) {
                cudaGraph_t g;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
                body(T, part);
                ck(cudaStreamEndCapture(st, &g), "end capture");
                ck(cudaGraphInstantiate(&graphs[mi][part][T][active], g, 0), "instantiate");
                cudaGraphDestroy(g);
            }
        mode = keep;
    }
    void run1(const int32_t* tokens, int T, Recur m) {
        const int32_t* tk[MAXS] = {tokens};
        const int Ts[MAXS] = {T};
        run(tk, Ts, m);
    }

    void commit_body() {
        for (int il = 0; il < (int)L.size(); ++il) {
            Layer& l = L[il];
            if (l.ple)
                op_ple_conv(nullptr, ple_gvn, ple_hist, reinterpret_cast<const uint16_t*>(l.pleconv.d), nullptr,
                            Recur::Commit, rows, slots, st);
            if (!l.recr) continue;
            op_gdn_conv(qkvz[il], conv_state[il], f32(l.conv), nullptr, Recur::Commit, rows, slots, st);
            op_gdn_step(convout[il], bab[il], f32(l.dt), f32(l.a), S[il], nullptr, Recur::Commit, rows, slots, st);
        }
    }

    void build_commit() {
        if (commit_graph != nullptr) return;
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        commit_body();
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&commit_graph, g, 0), "instantiate");
        cudaGraphDestroy(g);
    }

    void accept(const int* n) {
        if (mode != Recur::Verify) throw std::runtime_error("engine: accept follows verify()");
        for (int sl = 0; sl < MAXS; ++sl) {
            const int w = sl < slots ? h_rows[stage ^ 1]->T[sl] : 0;
            if ((w > 0 && (n[sl] < 1 || n[sl] > w)) || (w == 0 && n[sl] != 0))
                throw std::runtime_error("engine: accept takes 1 to T tokens of each window verify() ran last");
            h_n[sl] = n[sl];
        }
        ck(cudaMemcpyAsync(reinterpret_cast<char*>(rows) + offsetof(StepRows, n), h_n, MAXS * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st),
           "commit counts");
        build_commit();
        ck(cudaGraphLaunch(commit_graph, st), "commit");
        for (int sl = 0; sl < slots; ++sl)
            if (n[sl] > 0) {
                ses[sl].position = ses[sl].window_start + n[sl];
                ses[sl].history.resize(ses[sl].position);
            }
        mode = Recur::Step;
    }

    void body(int T, int part) {
        if (part == 0) op_embed(embd.d, embd.type, embd_rb, tok, T, res, st);
        if (part == 1 && ple_table != nullptr) op_ple_rows(ple_raw, ple_rb, ple_type, T, ple_e, st);
        const int l0 = part == 0 ? 0 : ple_first, l1 = part == 0 ? ple_first : (int)L.size();
        for (int il = l0; il < l1; ++il) {
            Layer& l = L[il];
            // the MoE phase before this layer leaves its sum for this layer's first mix, except before the PLE layer
            // (which reads the streams first)
            const int moe_stride = il > 0 ? (int)L[il - 1].hcfdi.rows : 0;
            if (l.ple) {
                if (il > 0) {
                    moe_combine(ms, T, out, st);
                    op_hc_combine(res, out, loinj + LR, moe_stride, T, st);
                }
                ple(l, T);
            }
            const Weight& first = l.recr ? l.qkvz : l.wq;
            hc(l.hcan, l.hcadi, l.hcaup, T, nullptr, 0, l.ple ? 0 : moe_stride, first.d, wbytes(first));
            if (tap_slot[il] >= 0)
                ck(cudaMemcpy2DAsync(tapbuf + (size_t)tap_slot[il] * NE, opt.taps.size() * NE * sizeof(float), mixed,
                                     NE * sizeof(float), NE * sizeof(float), T, cudaMemcpyDeviceToDevice, st),
                   "tap");
            if (l.recr)
                gdn(l, il, T);
            else
                qsa(l, il, T);
            hc(l.hcfn, l.hcfdi, l.hcfup, T, l.recr ? &l.sout : &l.wo, (int)l.hcadi.rows, 0, l.moe.router,
               (size_t)kMats * kHidden * sizeof(float));
            moe_forward(l.moe, mixed, T, ms, nullptr, st);
            if (decode_routes != nullptr) moe_count(ms.topk, T, decode_routes + il * kExperts, st);
        }
        if (part == 0) return;
        hc(ohn, ohd, ohu, T, nullptr, 0, (int)L.back().hcfdi.rows, head.d, wbytes(head));
        matmul(head, mixed, T, logits);
    }
    double ple_ms = 0.0;
};

}  // namespace q4
