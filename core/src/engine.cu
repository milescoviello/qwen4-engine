#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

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

namespace q4 {
namespace {

using namespace geo;
constexpr int MAXT = 16;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("engine ") + what + ": " + cudaGetErrorString(e));
}

template <class P>
P* dalloc(size_t n) {
    P* p;
    ck(cudaMalloc(&p, n * sizeof(P)), "alloc");
    ck(cudaMemset(p, 0, n * sizeof(P)), "memset");
    return p;
}

/// A matrix ready for its kernel: tiled for IQ4_XS / IQ4_NL / Q5_K / Q6_K, as stored for BF16 and F32.
struct Weight {
    int type = -1;
    uint8_t* d = nullptr;
    int64_t rows = 0;
    int K = 0;
};

}  // namespace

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
    std::vector<uint64_t> last_counts;  // adapt_experts: the counts at its last call and each expert's decaying score
    std::vector<double> score;
    // VRAM only a prompt group uses (staging, the group's chunk buffers), lent between groups to copies of experts in
    // host memory: a slot an expert each, and which (layer, expert) holds it
    struct Lent {
        int l = -1, e = -1;
    };
    std::vector<uint8_t*> pool;
    std::vector<Lent> lent;
    // takes back every loan (the tables only: each expert's host copy stays), before a group writes over the slots
    void revoke_loans() {
        std::vector<char> touched(L.size(), 0);
        for (Lent& x : lent) {
            if (x.l < 0) continue;
            moe_unloan(L[x.l].moe, x.e);
            touched[x.l] = 1;
            x = Lent{};
        }
        for (size_t l = 0; l < L.size(); ++l)
            if (touched[l]) moe_commit(L[l].moe, st);
    }
    unsigned long long* counts = nullptr;  // [layer][256] decode windows' routing counts with opt.count_experts
    Weight embd, head, ohn, ohd, ohu;
    uint64_t embd_rb = 0;  // bytes per embedding row
    const TensorInfo* ple_table = nullptr;
    uint64_t ple_rb = 0;  // bytes per PLE table row
    std::vector<int64_t> ple_mult, ple_off, ple_vs;
    int64_t eos = 248044;
    int V = 0;
    cudaStream_t st = nullptr, side[2] = {};
    cudaEvent_t forked = nullptr, joined[2] = {};
    cudaEvent_t ev[4] = {};  // around the last step's two graphs

    QAct qa;
    BAct ba;
    float *bscratch, *res, *loinj, *mixed, *out, *gdo, *qg, *kk, *vv, *iqb, *ikb, *attn, *logits, *ple_e, *ple_k,
        *ple_kn, *ple_qn, *ple_v, *ple_g, *ple_gv, *ple_gvn, *ple_hist, *tapbuf, *apart, *amscr;
    int* alist = nullptr;       // op_attention_tok's lists
    uint8_t* astage = nullptr;  // and its copies of the cells in host memory
    int32_t *tok, *amax, *h_n, *h_amax;
    StepRows* rows;  // the step's rows on the device
    // pinned staging, two sets so a step never overwrites what the previous one is still copying
    int32_t* h_tok[2];
    StepRows* h_rows[2];
    uint8_t* h_ple[2];
    uint8_t* ple_raw;  // the step's PLE rows as stored, 16 a token
    cudaEvent_t staged[2];
    int stage = 0, ple_first = 0;
    // per mode (step, verify) and window size: the layers before the first PLE layer, then the rest (the host gathers
    // the PLE rows between); the commit of a verified window
    cudaGraphExec_t graphs[2][2][MAXT + 1] = {}, commit_graph = nullptr;
    Recur mode = Recur::Step;
    int slots = 1, window_T = 0;  // sessions; rows of the last step
    struct Session {
        int position = 0, window_start = 0, window_T = 0, reached = 0;  // reached: the furthest position written
        std::vector<int32_t> history;
    };
    std::vector<Session> ses;
    // with host K/V: the cells of each session pinned so far (the copies are reserved for max_ctx cells but pinned a
    // step of cells at a time as the session grows, so a short session leaves the RAM to the page cache)
    std::vector<int> host_cells;
    static constexpr int kHostStep = 1 << 16;  // cells (a whole number of 4 KB pages of K/V rows)
    uint8_t* kv_mem = nullptr;                 // the VRAM of every ring
    // the VRAM ring of session sl when the first holds `cells`: a short session (aux_ctx) keeps at most kAuxRing, its
    // side requests reading older cells from host memory
    static constexpr int kAuxRing = 4096;
    int ring_of(int sl, int cells) const {
        return std::min(sl == 0 || opt.aux_ctx <= 0 ? cells : std::min(cells, kAuxRing), ctx_of(sl));
    }
    // every QSA layer's K/V of each session: its ring of them in VRAM (the newest), all of its cells in pinned host
    // memory when the ring is shorter (reserved here, pinned by host_need)
    void alloc_kv(int cells) {
        bool host = false;
        for (int sl = 0; sl < opt.slots; ++sl) {
            const int ring = ring_of(sl, cells);
            if (ring >= ctx_of(sl)) continue;
            host = true;
            // a prompt chunk stores all its cells before its windows' attention reads them
            if (ring < kChunk + 2 * MAXT) throw std::runtime_error("engine: VRAM cells under a prompt chunk");
        }
        if (host && host_cells.empty()) {
            int dev = 0, direct = 0;
            ck(cudaGetDevice(&dev), "device");
            ck(cudaDeviceGetAttribute(&direct, cudaDevAttrCanUseHostPointerForRegisteredMem, dev), "device");
            if (!direct) throw std::runtime_error("engine: host K/V needs a device that reads registered host memory");
            host_cells.assign(opt.slots, 0);
        }
        // one allocation for all of them: cudaMalloc rounds each up to whole 2 MiB pages
        const size_t rb = (size_t)AKV * qsa::KVROW;
        size_t n = 0;
        for (const auto& l : L)
            for (int sl = 0; sl < opt.slots && !l.recr; ++sl) n += 2 * (size_t)ring_of(sl, cells) * rb;
        kv_mem = dalloc<uint8_t>(n);
        uint8_t* at = kv_mem;
        for (size_t il = 0; il < L.size(); ++il)
            for (int sl = 0; sl < opt.slots && !L[il].recr; ++sl) {
                KvCache& c = qs[il].kv[sl];
                const int ring = ring_of(sl, cells);
                const size_t half = (size_t)ring * rb;
                c.ring = ring;
                c.k = at;
                c.v = at + half;
                at += 2 * half;
                if (ring < ctx_of(sl) && c.hk == nullptr) {
                    // address space for every cell (the device reads them at their host addresses)
                    const size_t bytes = (size_t)opt.max_ctx * rb;
                    for (uint8_t** hp : {&c.hk, &c.hv}) {
                        void* h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                        if (h == MAP_FAILED) throw std::runtime_error("engine: no address space for the host K/V");
                        *hp = static_cast<uint8_t*>(h);
                    }
                }
            }
    }
    // the sessions whose cells all fit their ring keep no host copies (their address space given back)
    void drop_host_kv(int cells) {
        const size_t bytes = (size_t)opt.max_ctx * AKV * qsa::KVROW;
        bool any = false;
        for (int sl = 0; sl < opt.slots; ++sl) {
            if (ring_of(sl, cells) < ctx_of(sl)) {
                any = true;
                continue;
            }
            for (auto& q : qs)
                for (uint8_t** hp : {&q.kv[sl].hk, &q.kv[sl].hv})
                    if (*hp != nullptr) {
                        munmap(*hp, bytes);
                        *hp = nullptr;
                    }
        }
        if (!any) host_cells.clear();
    }
    void host_need(int sl, int cells) {
        if (host_cells.empty() || cells <= host_cells[sl]) return;
        const int to = std::min(opt.max_ctx, (cells + kHostStep - 1) / kHostStep * kHostStep);
        const size_t rb = (size_t)AKV * qsa::KVROW, a = (size_t)host_cells[sl] * rb,
                     n = (size_t)(to - host_cells[sl]) * rb;
        for (auto& q : qs)
            if (q.kv[sl].hk != nullptr)
                for (uint8_t* h : {q.kv[sl].hk, q.kv[sl].hv})
                    ck(cudaHostRegister(h + a, n, cudaHostRegisterMapped), "pinned K/V");
        host_cells[sl] = to;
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

    // a session's checkpointed state: (device pointer, floats) pieces
    std::vector<std::pair<float*, size_t>> state_of(int sl) {
        std::vector<std::pair<float*, size_t>> v;
        for (size_t il = 0; il < L.size(); ++il)
            if (L[il].recr) {
                v.emplace_back(conv_state[il] + (size_t)sl * 3 * QKV, (size_t)3 * QKV);
                v.emplace_back(S[il] + (size_t)sl * VH * HD * HD, (size_t)VH * HD * HD);
            } else {
                v.emplace_back(qs[il].ring[sl], (size_t)qsa::RING * ID);
            }
        v.emplace_back(ple_hist + (size_t)sl * 9 * HCD, (size_t)9 * HCD);
        return v;
    }
    // checkpoint (slot, id)'s pinned buffer: its own, a dropped one's, or a new one
    float* ckpt_buf(int slot, int id) {
        Checkpoint& c = ckpt[{slot, id}];
        if (c.buf == nullptr && !spare_ckpt.empty()) {
            c.buf = spare_ckpt.back();
            spare_ckpt.pop_back();
        } else if (c.buf == nullptr) {
            size_t n = 0;
            for (auto [p, k] : state_of(slot)) n += k;
            ck(cudaMallocHost(&c.buf, n * sizeof(float)), "checkpoint");
        }
        return c.buf;
    }
    // layer il's pieces of state_of(sl) (and the PLE history with its layer) into a checkpoint's buffer as they stand
    // after the chunk just read: the state at that chunk's end, as later chunks write only later cells
    void snap_layer(int il, int sl, float* buf) {
        const std::vector<std::pair<float*, size_t>> v = state_of(sl);
        auto put = [&](size_t i, size_t at) {
            ck(cudaMemcpyAsync(buf + at, v[i].first, v[i].second * sizeof(float), cudaMemcpyDeviceToHost, st),
               "checkpoint");
        };
        size_t i = 0, at = 0;
        for (int j = 0; j < il; ++j)
            for (int p = L[j].recr ? 2 : 1; p > 0; --p) at += v[i++].second;
        for (int p = L[il].recr ? 2 : 1; p > 0; --p, at += v[i++].second) put(i, at);
        if (L[il].ple) {
            size_t end = 0;
            for (size_t j = 0; j + 1 < v.size(); ++j) end += v[j].second;
            put(v.size() - 1, end);
        }
    }
    void copy_state(int sl, float* buf, bool out) {
        size_t at = 0;
        for (auto [p, n] : state_of(sl)) {
            ck(cudaMemcpyAsync(out ? buf + at : p, out ? p : buf + at, n * sizeof(float), cudaMemcpyDefault, st),
               "checkpoint");
            at += n;
        }
    }
    std::vector<int> tap_slot;  // per layer: its row in a tap, or -1
    MoeScratch ms;
    HcScratch hcs;
    // per GDN layer the window's inputs stay until the next step, for a commit: qkv/gate rows, conv outputs,
    // beta/alpha; the recurrent states hold one per session
    std::vector<float*> conv_state, S, qkvz, convout, bab;
    std::vector<QsaSessions> qs;  // per QSA layer
    // prompt chunks: the chunk's tokens, rows (a StepRows per window), streams, mixed rows, inject logits, MoE sums,
    // PLE rows and taps; its graph
    static constexpr int CW = Engine::kChunk / MAXT;
    int32_t* tok_c = nullptr;
    StepRows* rows_c = nullptr;
    uint8_t* ple_raw_c = nullptr;
    // a chunk's host side, two sets: the next chunk is staged while the one before runs
    struct ChunkStage {
        int32_t* tok = nullptr;
        StepRows *rows = nullptr, *all = nullptr;
        uint8_t* ple = nullptr;
        cudaEvent_t copied = nullptr;
    } cs[2];
    int cstage = 0;
    float *res_c, *mixed_c, *loinj_c, *moey_c, *ple_c, *tap_c;
    // the chunk's layer buffers: GDN rows, projections, QSA rows; its int8 and BF16 activations; the whole-chunk rows
    float *qkvz_c, *convout_c, *bab_c, *gdo_c, *proj_c, *qg_c, *kk_c, *vv_c, *iqb_c, *ikb_c, *attn_c, *bscr_c;
    uint2* xh;  // the chunk's activations as fp16 (prep_h) for the IQ4_XS and Q5_K matmuls
    uint4* xb_f;
    StepRows* rows_all = nullptr;
    HcChunkScratch hcc;
    MoeChunk mc;
    cudaGraphExec_t chunk_graph[Engine::kChunk / 16 + 1] = {};  // by chunk size / 16
    // prompt groups (experts in host memory, opt.prefill_chunks > 1): the buffers that live across layers hold gcap
    // chunks' tokens in a row (a group's chunks one after another, of any sizes; a lone chunk at the start) and a
    // whole-chunk StepRows for each of up to gcap + kSplits chunks; the VRAM copy of a layer's host experts and the
    // stream that brings it; the host side of two groups (one staged while the other runs)
    static constexpr int kSplits = 8;  // snapshot points a group takes
    struct ChunkBufs {
        int32_t* tok;
        StepRows *rows, *all;
        uint8_t* ple_raw;
        float *res, *mixed, *loinj, *moey, *ple, *tap;
    } cb{};
    int gcap = 1;
    std::vector<int> gat = {0};  // the last group's chunk starts and end
    uint8_t* staging = nullptr;
    cudaStream_t copy_st = nullptr;
    cudaEvent_t stage_free = nullptr, stage_ready = nullptr;
    // a group's host side: its chunks' tokens and rows, and the PLE rows of all its tokens in order (from a thread
    // started while the group before ran, when it holds pre_n tokens of session pre_sl from pre_pos)
    struct GroupStage {
        std::vector<ChunkStage> c;
        uint8_t* ple = nullptr;
        cudaEvent_t copied = nullptr;
        std::thread pre;
        int pre_sl = -1, pre_pos = -1, pre_n = 0;
    } gstage[2];
    int gsel = 0;

    explicit Impl(const EngineOptions& o) : f(o.gguf), opt(o) {}
    ~Impl() {
        for (GroupStage& g : gstage)
            if (g.pre.joinable()) g.pre.join();
    }
    int ctx_of(int sl) const { return sl == 0 || opt.aux_ctx <= 0 ? opt.max_ctx : std::min(opt.aux_ctx, opt.max_ctx); }

    // the routed experts each layer keeps in VRAM; empty: all of them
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
    // the window's activations in the form w's kernel reads (qa for the int8 kernels, ba for BF16)
    void prep(const Weight& w, const float* x, int T, cudaStream_t s) {
        if (int8_input(w))
            quantize_act(x, T, w.K, qa, s);
        else if (w.type == (int)TensorType::BF16)
            prep_bf16(x, T, w.K, ba, s);
        else
            throw std::runtime_error("engine: matmul on an unsupported type");
    }
    /// y[t][o] = W[o] . x[t] for the activations of the last prep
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
    // side streams for independent work inside a step: fork() lets them start from here, join() waits for them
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

    // the mix; with proj, first that projection of the int8 input in qa, added into the streams with the inject
    // logits of the mix before (loinj rows of inj_stride)
    // with moe_inj_stride > 0 instead, first the last MoE phase's sum, added with the inject logits of the mix before
    // it
    void hc(const Weight& norm, const Weight& down, const Weight& up, int T, const Weight* proj = nullptr,
            int inj_stride = 0, int moe_inj_stride = 0) {
        if (down.type != (int)TensorType::BF16 || up.type != (int)TensorType::BF16)
            throw std::runtime_error("engine: hyper-connection matrices must be BF16");
        HcProj p;
        if (proj != nullptr)
            p = HcProj{
                proj->d, proj->K, qa.frag, qa.scale, loinj + LR, inj_stride, proj->type == (int)TensorType::IQ4_NL};
        const HcMoeSum m{ms.down, ms.topw, ms.slot_of, ms.shw, ms.count, loinj + LR, moe_inj_stride};
        hc_mix(res, f32(norm), reinterpret_cast<const uint16_t*>(down.d), (int)down.rows,
               reinterpret_cast<const uint16_t*>(up.d), T, hcs, loinj, mixed, proj ? &p : nullptr,
               moe_inj_stride > 0 ? &m : nullptr, st);
    }

    // the step's n-gram rows, as stored, from the host table through pinned memory to the device (the next part
    // dequantizes them)
    void ple_gather(const StepRows& R, int T, uint8_t* raw) {
        ple_rows(R, T, raw);
        ck(cudaMemcpyAsync(ple_raw, raw, (size_t)T * 16 * ple_rb, cudaMemcpyHostToDevice, st), "ple upload");
    }
    // T tokens' 16 n-gram rows each, as stored, into raw (host). A row hashes a token with the one or two before it in
    // its session; a token before the last end token reads as the end token, so only the end token's place among the
    // two matters. Every row's pages are requested before the first copy, so rows not in the page cache load together.
    void ple_rows(const StepRows& R, int T, uint8_t* raw) {
        const uint8_t* src[MAXT][16];
        for (int t = 0; t < T; ++t) {
            const std::vector<int32_t>& h = ses[R.rslot[t]].history;
            const int n = R.rpos[t] + 1;
            ple_srcs(h[n - 1], n >= 2 ? h[n - 2] : -1, n >= 3 ? h[n - 3] : -1, src[t]);
            for (int head = 0; head < 16 && ple_slow > 0; ++head) f.will_need(src[t][head], ple_rb);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < T; ++t)
            for (int head = 0; head < 16; ++head)
                std::memcpy(raw + ((size_t)t * 16 + head) * ple_rb, src[t][head], ple_rb);
        // rows waited on the disk (the table partly evicted, as when a long context's pinned K/V crowds the RAM): ask
        // for every row before the copies for the next 64 gathers, so they load together rather than a fault at a time
        if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(2) * (T * 16))
            ple_slow = 64;
        else if (ple_slow > 0)
            --ple_slow;
    }

    // a token's 16 n-gram rows in the table, from it and the two tokens before it (-1: none)
    void ple_srcs(int32_t t0, int32_t t1, int32_t t2, const uint8_t** src) const {
        const uint8_t* table = f.data(*ple_table);
        const uint64_t e = (uint64_t)eos;
        const uint64_t tk[3] = {(uint64_t)t0, t1 >= 0 ? (uint64_t)t1 : e,
                                t1 >= 0 && t2 >= 0 && t1 != eos ? (uint64_t)t2 : e};
        for (int ng = 2; ng <= 3; ++ng) {
            uint64_t mixed_id = tk[0] * (uint64_t)ple_mult[0];
            for (int p = 1; p < ng; ++p) mixed_id ^= tk[p] * (uint64_t)ple_mult[p];
            for (int hh = 0; hh < 8; ++hh) {
                const int head = (ng - 2) * 8 + hh;
                src[head] = table + (mixed_id % (uint64_t)ple_vs[head] + (uint64_t)ple_off[head]) * ple_rb;
            }
        }
    }
    // the n-gram rows of toks[2..n + 2) (toks[0..2): the two tokens before them, -1 for none) into raw in order. When
    // the first rows waited on the disk (the table partly evicted), every other row is asked for before the copies,
    // so the disk reads them together rather than a fault at a time.
    void ple_flat(const int32_t* toks, int n, uint8_t* raw) const {
        std::vector<const uint8_t*> src((size_t)n * 16);
        for (int t = 0; t < n; ++t) ple_srcs(toks[t + 2], toks[t + 1], toks[t], &src[(size_t)t * 16]);
        auto copy = [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) std::memcpy(raw + i * ple_rb, src[i], ple_rb);
        };
        const size_t probe = std::min<size_t>(src.size(), 1024);
        const auto t0 = std::chrono::steady_clock::now();
        copy(0, probe);
        if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(2) * probe)
            for (size_t i = probe; i < src.size(); ++i) f.will_need(src[i], ple_rb);
        copy(probe, src.size());
    }
    // the PLE rows of the n tokens after session sl's position, gathered on a thread into the next group's stage
    void prestage(int sl, const int32_t* tokens, int n) {
        if (ple_table == nullptr || staging == nullptr) return;
        GroupStage& gs = gstage[gsel];
        if (gs.pre.joinable()) gs.pre.join();
        n = std::min(n, gcap * kChunk);
        const Session& se = ses[sl];
        std::vector<int32_t> toks(n + 2);
        toks[0] = se.position >= 2 ? se.history[se.position - 2] : -1;
        toks[1] = se.position >= 1 ? se.history[se.position - 1] : -1;
        std::copy(tokens, tokens + n, toks.begin() + 2);
        ck(cudaEventSynchronize(gs.copied), "group staging");  // its last group's uploads are done
        gs.pre_sl = sl, gs.pre_pos = se.position, gs.pre_n = n;
        gs.pre = std::thread([this, &gs, toks = std::move(toks), n] { ple_flat(toks.data(), n, gs.ple); });
    }

    // window w of the chunk: the buffers the window ops read and write
    void chunk_window(int w) {
        res = res_c + (size_t)w * MAXT * HCD;
        mixed = mixed_c + (size_t)w * MAXT * NE;
        loinj = loinj_c + (size_t)w * MAXT * 512;
        ple_e = ple_c + (size_t)w * MAXT * NE;
        rows = rows_c + w;
    }
    // x [chunk][K] quantized a window at a time (int8, the chunk matmuls' input)
    void chunk_fp16(const float* x, int K, int C) { prep_h(x, C, K, xh, st); }
    // y = w . x over the chunk from the activations of the last chunk_quant (IQ4_XS, Q5_K: fp16 tensor cores, equal to
    // the window kernels up to rounding) or prep_bf16_chunk (BF16)
    void chunk_apply(const Weight& w, float* y, int C) {
        if (w.type == (int)TensorType::IQ4_XS)
            mmh_iq4xs(w.d, w.rows, w.K, xh, C / MAXT, y, st);
        else if (w.type == (int)TensorType::IQ4_NL)
            mmh_iq4nl(w.d, w.rows, w.K, xh, C / MAXT, y, st);
        else if (w.type == (int)TensorType::Q5_K)
            mmh_q5k(w.d, w.rows, w.K, xh, C / MAXT, y, st);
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
        op_gdn_conv(qkvz_c, conv_state[il], f32(l.conv), convout_c, Recur::Step, rows_all, slots, st);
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
        // per token, so the whole chunk at once: norms and rope of k, the indexer query and q, and every k/v cell (a
        // window's attention reads only cells up to its own positions)
        op_rms_heads(kk_c, AKV * AD, AD, AD, AKV, f32(l.kn), C, st);
        op_rope(kk_c, AKV * AD, AD, AKV, rows_all, C, st);
        op_store_kv(kk_c, vv_c, qs[il], rows_all, C, st);
        op_rms_heads(iqb_c, IH * ID, ID, ID, IH, f32(l.iqn), C, st);
        op_rope(iqb_c, IH * ID, ID, IH, rows_all, C, st);
        op_rms_heads(qg_c, AH * 2 * AD, 2 * AD, AD, AH, f32(l.qn), C, st);
        op_rope(qg_c, AH * 2 * AD, 2 * AD, AH, rows_all, C, st);
        // the indexer's key ring and pools, its selection and the attention a window at a time
        for (int w = 0; w < C / MAXT; ++w) {
            const StepRows* R = rows_c + w;
            const size_t t0 = (size_t)w * MAXT;
            op_pool_keys(ikb_c + t0 * ID, f32(l.ikn), qs[il], R, MAXT, st);
            op_qsa_select(iqb_c + t0 * IH * ID, qs[il], R, MAXT, slots, st);
            if (opt.attn_tok > 0)
                op_attention_tok(qg_c + t0 * AH * 2 * AD, qs[il], R, MAXT, slots, apart, alist, astage,
                                 attn_c + t0 * AH * AD, st);
            else
                op_attention(qg_c + t0 * AH * 2 * AD, qs[il], R, MAXT, slots, apart, attn_c + t0 * AH * AD, st);
        }
        chunk_fp16(attn_c, AH * AD, C);
        chunk_apply(l.wo, proj_c, C);
    }
    // a full chunk of one session, a layer at a time: the mixes, projections, GDN and MoE over the whole chunk (each
    // weight read once), PLE and the QSA kernels a 16-token window at a time; the last window's head
    void chunk_body(int C) {
        float *r0 = res, *m0 = mixed, *l0 = loinj, *p0 = ple_e;
        StepRows* s0 = rows;
        chunk_begin(C);
        for (int il = 0; il < (int)L.size(); ++il) {
            chunk_pre(il, C);
            moe_forward_chunk(L[il].moe, mixed_c, C, mc, moey_c, st);
        }
        chunk_end(C);
        res = r0, mixed = m0, loinj = l0, ple_e = p0, rows = s0;
    }
    void chunk_begin(int C) {
        op_embed(embd.d, embd.type, embd_rb, tok_c, C, res_c, st);
        if (ple_table != nullptr) op_ple_rows(ple_raw_c, ple_rb, C, ple_c, st);
    }
    // layer il of the chunk up to its MoE input (mixed_c)
    void chunk_pre(int il, int C) {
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
    // the whole-chunk mixes leave each token's inject logits at a stride of the matrix's rows; the last window's head
    void chunk_end(int C) {
        const int cw = C / MAXT;
        chunk_window(cw - 1);
        const int fr = (int)L.back().hcfdi.rows;
        op_hc_combine(res, moey_c + (size_t)(cw - 1) * MAXT * NE, loinj_c + (size_t)(cw - 1) * MAXT * fr + LR, fr, MAXT,
                      st);
        hc(ohn, ohd, ohu, MAXT);
        matmul(head, mixed, MAXT, logits);
    }
    // the chunks from at[k] to at[k + 1] a layer at a time: each layer's work up to the MoE for every chunk while the
    // copy stream brings the layer's host experts into staging, then every chunk's MoE from there (the host experts
    // cross PCIe once for the group); the last chunk's head. After chunk k of each layer, with snap[k], that layer's
    // part of session sl's state goes there.
    void group_body(const std::vector<int>& at, const std::vector<float*>& snap, int sl) {
        const int g = (int)at.size() - 1;
        auto size = [&](int k) { return at[k + 1] - at[k]; };
        float *r0 = res, *m0 = mixed, *l0 = loinj, *p0 = ple_e;
        StepRows* s0 = rows;
        for (int k = 0; k < g; ++k) {
            use_chunk(k);
            chunk_begin(size(k));
        }
        for (int il = 0; il < (int)L.size(); ++il) {
            const MoeWeights& w = L[il].moe;
            const bool staged = w.gu_stage != nullptr;
            if (staged) {
                ck(cudaEventRecord(stage_free, st), "stage");
                ck(cudaStreamWaitEvent(copy_st, stage_free, 0), "stage");
                ck(cudaMemcpyAsync(staging, w.host_mem, w.host_bytes, cudaMemcpyHostToDevice, copy_st), "stage");
                ck(cudaEventRecord(stage_ready, copy_st), "stage");
            }
            for (int k = 0; k < g; ++k) {
                use_chunk(k);
                chunk_pre(il, size(k));
                if (snap[k] != nullptr) snap_layer(il, sl, snap[k]);
            }
            if (staged) ck(cudaStreamWaitEvent(st, stage_ready, 0), "stage");
            const MoeWeights v = staged ? moe_staged(w) : w;
            // runs of adjacent chunks (their rows follow each other) up to mc.cap tokens: each expert's weights are
            // read once a run
            for (int k = 0, e; k < g; k = e) {
                for (e = k + 1; e < g && at[e + 1] - at[k] <= mc.cap;) ++e;
                use_chunk(k);
                moe_forward_chunk(v, mixed_c, at[e] - at[k], mc, moey_c, st);
            }
        }
        use_chunk(g - 1);
        chunk_end(size(g - 1));
        use_chunk(0);
        res = r0, mixed = m0, loinj = l0, ple_e = p0, rows = s0;
    }
    // the buffers of the last group's chunk k: its tokens' rows from gat[k]
    void use_chunk(int k) {
        const size_t t = gat[k];
        tok_c = cb.tok + t, rows_c = cb.rows + t / MAXT, rows_all = cb.all + k;
        ple_raw_c = cb.ple_raw + t * 16 * ple_rb;
        res_c = cb.res + t * HCD, mixed_c = cb.mixed + t * NE, loinj_c = cb.loinj + t * 512, moey_c = cb.moey + t * NE;
        ple_c = cb.ple + t * NE, tap_c = cb.tap + t * std::max<size_t>(opt.taps.size(), 1) * NE;
    }
    // the host side of a chunk of C tokens of session sl at position pos: its tokens, a StepRows per window and one
    // for the whole chunk, with ple its PLE rows
    void stage_chunk(ChunkStage& c, int sl, int pos, const int32_t* tokens, int C, bool ple = true) {
        const int cw = C / MAXT;
        std::memcpy(c.tok, tokens, C * sizeof(int32_t));
        for (int w = 0; w < cw; ++w) {
            StepRows& R = c.rows[w];
            R = StepRows{};
            R.T[sl] = MAXT;
            R.pos[sl] = pos + w * MAXT;
            R.ahead[sl] = C - (w + 1) * MAXT;
            for (int s = 0, r = 0; s < MAXS; ++s) R.r0[s] = r, r += R.T[s];
            for (int t = 0; t < MAXT; ++t) R.rpos[t] = R.pos[sl] + t, R.rslot[t] = sl;
            if (ple_table != nullptr && ple) ple_rows(R, MAXT, c.ple + (size_t)w * MAXT * 16 * ple_rb);
        }
        *c.all = StepRows{};
        c.all->T[sl] = C;
        c.all->pos[sl] = pos;
        for (int s = 0, r = 0; s < MAXS; ++s) c.all->r0[s] = r, r += c.all->T[s];
    }
    // into the current chunk's buffers (use_chunk), the PLE rows from ple
    void upload_chunk(const ChunkStage& c, int C, const uint8_t* ple) {
        ck(cudaMemcpyAsync(tok_c, c.tok, C * sizeof(int32_t), cudaMemcpyHostToDevice, st), "tokens");
        ck(cudaMemcpyAsync(rows_c, c.rows, C / MAXT * sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
        ck(cudaMemcpyAsync(rows_all, c.all, sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
        if (ple_table != nullptr)
            ck(cudaMemcpyAsync(ple_raw_c, ple, (size_t)C * 16 * ple_rb, cudaMemcpyHostToDevice, st), "ple upload");
    }

    // a chunk of C tokens of session sl
    void chunk(int sl, const int32_t* tokens, int C) {
        if (mode == Recur::Verify) throw std::runtime_error("engine: accept() the verified window before a prefill");
        if (C < MAXT || C > Engine::kChunk || C % MAXT != 0)
            throw std::runtime_error("engine: a chunk is a multiple of 16 tokens, up to kChunk");
        Session& se = ses[sl];
        if (se.position + C > ctx_of(sl)) throw std::runtime_error("engine: past the session's cells");
        host_need(sl, se.position + C);
        ChunkStage& c = cs[cstage];
        cstage ^= 1;
        ck(cudaEventSynchronize(c.copied), "chunk staging");
        se.window_start = se.position;
        se.history.insert(se.history.end(), tokens, tokens + C);
        stage_chunk(c, sl, se.position, tokens, C);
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

    // n tokens of session sl as one prompt group (group_body) in the chunks group_plan makes of it, with checkpoint
    // ids[i] at snapshot point snaps[i]
    void group(int sl, const int32_t* tokens, int n, const int* snaps, const int* ids, int ns) {
        if (mode == Recur::Verify) throw std::runtime_error("engine: accept() the verified window before a prefill");
        if (ns > kSplits) throw std::runtime_error("engine: up to 8 snapshot points a group");
        std::vector<int> at(gcap + ns + 1);
        if (staging == nullptr || Engine::group_plan(n, gcap, snaps, ns, at.data()) != n)
            throw std::runtime_error("engine: a prompt group is up to prefill_chunks chunks (group_plan)");
        at.resize(std::find(at.begin(), at.end(), n) - at.begin() + 1);
        const int g = (int)at.size() - 1;
        std::vector<float*> snap(g, nullptr);
        for (int i = 0; i < ns; ++i) {
            const auto k = std::find(at.begin() + 1, at.end(), snaps[i]);
            if (k == at.end() || (i > 0 && snaps[i] <= snaps[i - 1]))
                throw std::runtime_error("engine: snapshot points ascend within the group, at chunk ends");
            snap[k - at.begin() - 1] = ckpt_buf(sl, ids[i]);
        }
        Session& se = ses[sl];
        const int pos0 = se.position;
        if (se.position + n > ctx_of(sl)) throw std::runtime_error("engine: past the session's cells");
        revoke_loans();
        host_need(sl, se.position + n);
        GroupStage& gs = gstage[gsel];
        gsel ^= 1;
        if (gs.pre.joinable()) gs.pre.join();
        ck(cudaEventSynchronize(gs.copied), "group staging");
        if (ple_table != nullptr && !(gs.pre_sl == sl && gs.pre_pos == pos0 && gs.pre_n >= n)) {
            std::vector<int32_t> toks(n + 2);
            toks[0] = pos0 >= 2 ? se.history[pos0 - 2] : -1;
            toks[1] = pos0 >= 1 ? se.history[pos0 - 1] : -1;
            std::copy(tokens, tokens + n, toks.begin() + 2);
            ple_flat(toks.data(), n, gs.ple);
        }
        gs.pre_sl = -1;
        se.window_start = se.position;
        se.history.insert(se.history.end(), tokens, tokens + n);
        gat = at;  // the chunks' buffers (use_chunk)
        for (int k = 0; k < g; ++k) {
            const int C = at[k + 1] - at[k];
            stage_chunk(gs.c[k], sl, pos0 + at[k], tokens + at[k], C, false);
            use_chunk(k);
            upload_chunk(gs.c[k], C, gs.ple + (size_t)at[k] * 16 * ple_rb);
        }
        use_chunk(0);
        ck(cudaEventRecord(gs.copied, st), "group staging");
        // launched as it goes, not as a graph: a group's graph holds about 100 MiB of VRAM for each size (tens of
        // thousands of nodes), and the launches cost little beside the second or so a group takes
        group_body(at, snap, sl);
        for (int i = 0; i < ns; ++i) {
            Checkpoint& c = ckpt[{sl, ids[i]}];
            c.position = pos0 + snaps[i];
            c.history.assign(se.history.begin(), se.history.begin() + c.position);
        }
        mode = Recur::Step;
        window_T = MAXT;
        se.position += n;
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

    // beta/alpha (BF16) beside qkv/gate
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

    // three chains from the quantized (and BF16) mixed streams: q, k/v into the cache, the indexer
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
        if (opt.attn_tok > 1)
            op_attention_tok(qg, qs[il], rows, T, slots, apart, alist, astage, attn, st);
        else
            op_attention(qg, qs[il], rows, T, slots, apart, attn, st);
        prep(l.wo, attn, T, st);  // the output projection runs inside the next mix
    }

    // a step of session s's tokens[s][0..Ts[s]) for every s, as rows in session order
    void run(const int32_t* const* tokens, const int* Ts, Recur m) {
        if (mode == Recur::Verify)
            throw std::runtime_error("engine: accept() the verified window before the next step");
        int T = 0;
        for (int sl = 0; sl < MAXS; ++sl) {
            if (Ts[sl] < 0 || (sl >= slots && Ts[sl] != 0)) throw std::runtime_error("engine: no such session");
            if (ses.size() > (size_t)sl && ses[sl].position + Ts[sl] > ctx_of(sl))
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
        for (int part = 0; part < 2; ++part)
            if (graphs[mi][part][T] == nullptr) {
                cudaGraph_t g;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
                body(T, part);
                ck(cudaStreamEndCapture(st, &g), "end capture");
                ck(cudaGraphInstantiate(&graphs[mi][part][T], g, 0), "instantiate");
                cudaGraphDestroy(g);
            }
        ck(cudaEventRecord(ev[0], st), "event");
        ck(cudaGraphLaunch(graphs[mi][0][T], st), "launch");
        ck(cudaEventRecord(ev[1], st), "event");
        if (ple_table != nullptr) ple_gather(R, T, h_ple[sg]);
        ck(cudaEventRecord(staged[sg], st), "event");
        ck(cudaEventRecord(ev[2], st), "event");
        ck(cudaGraphLaunch(graphs[mi][1][T], st), "launch");
        ck(cudaEventRecord(ev[3], st), "event");
        for (int sl = 0; sl < slots; ++sl) {
            ses[sl].position += Ts[sl];
            ses[sl].reached = std::max(ses[sl].reached, ses[sl].position);
        }
    }
    void run1(const int32_t* tokens, int T, Recur m) {
        const int32_t* tk[MAXS] = {tokens};
        const int Ts[MAXS] = {T};
        run(tk, Ts, m);
    }

    // each session's recurrent states over the first n[s] tokens of its window in the last (verified) step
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

    // after a verified step: session s keeps the first n[s] tokens of its window (those it ran)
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
        if (commit_graph == nullptr) {
            cudaGraph_t g;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            commit_body();
            ck(cudaStreamEndCapture(st, &g), "end capture");
            ck(cudaGraphInstantiate(&commit_graph, g, 0), "instantiate");
            cudaGraphDestroy(g);
        }
        ck(cudaGraphLaunch(commit_graph, st), "commit");
        for (int sl = 0; sl < slots; ++sl)
            if (n[sl] > 0) {
                ses[sl].position = ses[sl].window_start + n[sl];
                ses[sl].history.resize(ses[sl].position);
            }
        mode = Recur::Step;
    }

    // one window step, everything on the device (captured once per T): part 0 is the embedding and the layers before
    // the first PLE layer, part 1 the rest
    void body(int T, int part) {
        if (part == 0) op_embed(embd.d, embd.type, embd_rb, tok, T, res, st);
        if (part == 1 && ple_table != nullptr) op_ple_rows(ple_raw, ple_rb, T, ple_e, st);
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
            hc(l.hcan, l.hcadi, l.hcaup, T, nullptr, 0, l.ple ? 0 : moe_stride);
            if (tap_slot[il] >= 0)
                ck(cudaMemcpy2DAsync(tapbuf + (size_t)tap_slot[il] * NE, opt.taps.size() * NE * sizeof(float), mixed,
                                     NE * sizeof(float), NE * sizeof(float), T, cudaMemcpyDeviceToDevice, st),
                   "tap");
            if (l.recr)
                gdn(l, il, T);
            else
                qsa(l, il, T);
            hc(l.hcfn, l.hcfdi, l.hcfup, T, l.recr ? &l.sout : &l.wo, (int)l.hcadi.rows);
            moe_forward(l.moe, mixed, T, ms, nullptr, st);
            if (counts != nullptr) moe_count(ms.topk, T, counts + il * kExperts, st);
        }
        if (part == 0) return;
        hc(ohn, ohd, ohu, T, nullptr, 0, (int)L.back().hcfdi.rows);
        matmul(head, mixed, T, logits);
    }
    // gathers left that ask for their rows first: the table (14 GB) stays on the disk but for the rows read lately, so
    // the first gathers and those after one waited on the disk ask for every row before the copies
    int ple_slow = 64;
};

Engine::Engine(const EngineOptions& o) : p_(new Impl(o)) {
    Impl& I = *p_;
    ck(cudaStreamCreate(&I.st), "stream");
    for (auto& e : I.ev) ck(cudaEventCreate(&e), "event");
    for (auto& s : I.side) ck(cudaStreamCreate(&s), "stream");
    ck(cudaEventCreateWithFlags(&I.forked, cudaEventDisableTiming), "event");
    for (auto& e : I.joined) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    const auto recr = I.f.get_ints("qwen4exp.attention.recurrent_layers");
    I.L.resize(40);
    const std::vector<ExpertRow> home = I.expert_homes();
    if (o.prefill_chunks > 1) {
        if (home.empty()) throw std::runtime_error("engine: prefill_chunks above 1 needs experts in host memory");
        int most = 0;
        for (const ExpertRow& r : home) most = std::max(most, (int)std::count(r.begin(), r.end(), false));
        const bool nl = I.f.need("blk.0.ffn_gate_exps.weight").type == TensorType::IQ4_NL;
        I.staging = dalloc<uint8_t>((size_t)most * moe_expert_bytes(nl));
        ck(cudaStreamCreateWithFlags(&I.copy_st, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&I.stage_free, cudaEventDisableTiming), "event");
        ck(cudaEventCreateWithFlags(&I.stage_ready, cudaEventDisableTiming), "event");
    }
    for (int il = 0; il < 40; ++il) {
        auto& l = I.L[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        l.recr = recr[il] != 0;
        l.hcan = I.load(b + "hc_attn_norm.weight");
        l.hcadi = I.load(b + "hc_attn_down_inject.weight");
        l.hcaup = I.load(b + "hc_attn_up.weight");
        l.hcfn = I.load(b + "hc_ffn_norm.weight");
        l.hcfdi = I.load(b + "hc_ffn_down_inject.weight");
        l.hcfup = I.load(b + "hc_ffn_up.weight");
        if (l.recr) {
            l.qkvz = I.load(b + "attn_qkv_gate.weight");
            l.ba = I.load(b + "ssm_beta_alpha.weight");
            l.conv = I.load(b + "ssm_conv1d.weight");
            l.dt = I.load(b + "ssm_dt.bias");
            l.a = I.load(b + "ssm_a");
            l.snorm = I.load(b + "ssm_norm.weight");
            l.sout = I.load(b + "ssm_out.weight");
            if (!Impl::four_bit(l.sout) || l.sout.rows != NE)
                throw std::runtime_error("engine: the mix runs ssm_out as IQ4_XS or IQ4_NL with 2048 rows: " + b);
        } else {
            l.wq = I.load(b + "attn_q.weight");
            l.wk = I.load(b + "attn_k.weight");
            l.wv = I.load(b + "attn_v.weight");
            l.wo = I.load(b + "attn_output.weight");
            if (!Impl::four_bit(l.wo) || l.wo.rows != NE)
                throw std::runtime_error("engine: the mix runs attn_output as IQ4_XS or IQ4_NL with 2048 rows: " + b);
            l.qn = I.load(b + "attn_q_norm.weight");
            l.kn = I.load(b + "attn_k_norm.weight");
            l.iq = I.load(b + "indexer.q_proj.weight");
            l.ik = I.load(b + "indexer.k_proj.weight");
            l.iqn = I.load(b + "indexer.q_norm.weight");
            l.ikn = I.load(b + "indexer.k_norm.weight");
            // q/k/v share one quantized input, the indexer pair one BF16 input
            if (!Impl::int8_input(l.wq) || !Impl::int8_input(l.wk) || !Impl::int8_input(l.wv) ||
                l.iq.type != (int)TensorType::BF16 || l.ik.type != (int)TensorType::BF16 || l.wk.K != l.wq.K ||
                l.wv.K != l.wq.K || l.ik.K != l.iq.K)
                throw std::runtime_error("engine: unexpected attention projection types in " + b);
        }
        if (I.f.find(b + "ple_key.weight")) {
            l.ple = true;
            l.plek = I.load(b + "ple_key.weight");
            l.plev = I.load(b + "ple_value.weight");
            l.plenk = I.load(b + "ple_norm_key.weight");
            l.plenq = I.load(b + "ple_norm_query.weight");
            l.plenc = I.load(b + "ple_norm_conv.weight");
            l.pleconv = I.load(b + "ple_conv1d.weight");
        }
        auto raw = [&](const std::string& n) {
            const TensorInfo& t = I.f.need(b + n);
            uint8_t* d = dalloc<uint8_t>(t.bytes);
            ck(cudaMemcpy(d, I.f.data(t), t.bytes, cudaMemcpyHostToDevice), n.c_str());
            I.f.release(t);
            return d;
        };
        MoeRaw mr{};
        {
            const TensorType et = I.f.need(b + "ffn_gate_exps.weight").type;
            for (const char* n : {"ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                                  "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
                if (I.f.need(b + n).type != et || (et != TensorType::IQ4_XS && et != TensorType::IQ4_NL))
                    throw std::runtime_error("engine: the experts of " + b + " are not all IQ4_XS or all IQ4_NL");
            mr.nl = et == TensorType::IQ4_NL;
        }
        uint8_t* g = raw("ffn_gate_exps.weight");
        uint8_t* u = raw("ffn_up_exps.weight");
        uint8_t* dn = raw("ffn_down_exps.weight");
        uint8_t* sg = raw("ffn_gate_shexp.weight");
        uint8_t* su = raw("ffn_up_shexp.weight");
        uint8_t* sd = raw("ffn_down_shexp.weight");
        uint8_t* rt = raw("ffn_gate_inp.weight");
        uint8_t* srt = raw("ffn_gate_inp_shexp.weight");
        mr.gate = g;
        mr.up = u;
        mr.down = dn;
        mr.sh_gate = sg;
        mr.sh_up = su;
        mr.sh_down = sd;
        mr.router = reinterpret_cast<const float*>(rt);
        mr.sh_router = reinterpret_cast<const float*>(srt);
        l.moe = moe_prepare(mr, I.st, home.empty() ? nullptr : home[il].data(), I.staging);
        for (uint8_t* p : {g, u, dn, sg, su, sd, rt, srt}) cudaFree(p);
    }
    {
        const TensorInfo& t = I.f.need("token_embd.weight");
        I.embd.type = (int)t.type;
        I.embd.K = (int)t.shape[0];
        I.embd.rows = t.shape[1];
        I.embd_rb = t.bytes / (uint64_t)t.shape[1];
        if (o.expert_vram_mib > 0) {
            // a card short of VRAM reads a step's few rows from pinned host memory and spends the room on experts
            uint8_t* h = nullptr;
            ck(cudaHostAlloc(&h, t.bytes, cudaHostAllocMapped), "token_embd");
            std::memcpy(h, I.f.data(t), t.bytes);
            ck(cudaHostGetDevicePointer(&I.embd.d, h, 0), "token_embd");
        } else {
            I.embd.d = dalloc<uint8_t>(t.bytes);
            ck(cudaMemcpy(I.embd.d, I.f.data(t), t.bytes, cudaMemcpyHostToDevice), "token_embd");
        }
        I.f.release(t);
    }
    I.head = I.load("output.weight");
    I.ohn = I.load("output_hc_norm.weight");
    I.ohd = I.load("output_hc_down.weight");
    I.ohu = I.load("output_hc_up.weight");
    I.V = (int)I.head.rows;
    I.ple_table = I.f.find("per_layer_token_embd.weight");
    if (I.ple_table != nullptr) {
        if (I.ple_table->type != TensorType::Q5_0 || I.ple_table->shape[0] * 16 != NE)
            throw std::runtime_error("engine: the PLE table must be Q5_0 rows of 128 values");
        I.ple_rb = (uint64_t)I.ple_table->shape[0] / 32 * 22;
    }
    I.ple_mult = I.f.get_ints("qwen4exp.ple.layer_multipliers");
    I.ple_off = I.f.get_ints("qwen4exp.ple.head_offsets");
    I.ple_vs = I.f.get_ints("qwen4exp.ple.head_vocab_sizes");

    I.qa.frag = dalloc<uint4>(qact_frag_bytes(8192) / 16);
    I.qa.scale = dalloc<float4>(qact_scale_bytes(8192) / 16);
    I.ba.frag = dalloc<uint4>(bact_bytes(8192) / 16);
    I.bscratch = dalloc<float>(mmb_scratch_floats(8192, 8192));
    I.res = dalloc<float>(MAXT * HCD);
    I.loinj = dalloc<float>(MAXT * 512);
    I.mixed = dalloc<float>(MAXT * NE);
    I.out = dalloc<float>(MAXT * NE);
    I.gdo = dalloc<float>(MAXT * VH * HD);
    I.qg = dalloc<float>(MAXT * AH * 2 * AD);
    I.kk = dalloc<float>(MAXT * AKV * AD);
    I.vv = dalloc<float>(MAXT * AKV * AD);
    I.iqb = dalloc<float>(MAXT * IH * ID);
    I.ikb = dalloc<float>(MAXT * ID);
    I.attn = dalloc<float>(MAXT * AH * AD);
    I.apart = dalloc<float>(attn_part_floats());
    if (o.attn_tok > 0) {
        I.alist = dalloc<int>(attn_tok_ints());
        I.astage = dalloc<uint8_t>(attn_tok_stage_bytes());
    }
    I.amscr = dalloc<float>(argmax_scratch_floats(MAXT));
    I.topscr = dalloc<float>(topn_scratch_floats(MAXT));
    I.topv = dalloc<float>(MAXT * 32);
    I.topi = dalloc<int32_t>(MAXT * 32);
    ck(cudaMallocHost(&I.h_topv, MAXT * 32 * sizeof(float)), "pinned");
    ck(cudaMallocHost(&I.h_topi, MAXT * 32 * sizeof(int32_t)), "pinned");
    I.logits = dalloc<float>((size_t)MAXT * I.V);
    I.ple_e = dalloc<float>(MAXT * NE);
    I.ple_raw = dalloc<uint8_t>(std::max<size_t>(MAXT * 16 * I.ple_rb, 1));
    I.ple_k = dalloc<float>(MAXT * HCD);
    I.ple_kn = dalloc<float>(MAXT * HCD);
    I.ple_qn = dalloc<float>(MAXT * HCD);
    I.ple_v = dalloc<float>(MAXT * NE);
    I.ple_g = dalloc<float>(MAXT * HC);
    I.ple_gv = dalloc<float>(MAXT * HCD);
    I.ple_gvn = dalloc<float>(MAXT * HCD);
    if (o.slots < 1 || o.slots > MAXS) throw std::runtime_error("engine: 1 to 4 sessions");
    I.slots = o.slots;
    I.ses.resize(o.slots);
    I.ple_hist = dalloc<float>((size_t)o.slots * 9 * HCD);
    I.tok = dalloc<int32_t>(MAXT);
    I.rows = dalloc<StepRows>(1);
    I.amax = dalloc<int32_t>(MAXT);
    ck(cudaMallocHost(&I.h_n, MAXS * sizeof(int32_t)), "pinned");
    ck(cudaMallocHost(&I.h_amax, MAXT * sizeof(int32_t)), "pinned");
    I.tap_slot.assign(I.L.size(), -1);
    for (size_t i = 0; i < o.taps.size(); ++i) {
        if (o.taps[i] < 0 || o.taps[i] >= (int)I.L.size() || I.tap_slot[o.taps[i]] >= 0)
            throw std::runtime_error("engine: tap layers must be distinct layers of the model");
        I.tap_slot[o.taps[i]] = (int)i;
    }
    I.tapbuf = dalloc<float>((size_t)MAXT * std::max<size_t>(o.taps.size(), 1) * NE);
    for (int i = 0; i < 2; ++i) {
        ck(cudaMallocHost(&I.h_tok[i], MAXT * sizeof(int32_t)), "pinned");
        ck(cudaMallocHost(&I.h_rows[i], sizeof(StepRows)), "pinned");
        ck(cudaMallocHost(&I.h_ple[i], std::max<size_t>(MAXT * 16 * I.ple_rb, 1)), "pinned");
        ck(cudaEventCreateWithFlags(&I.staged[i], cudaEventDisableTiming), "event");
    }
    while (I.ple_first < (int)I.L.size() && !I.L[I.ple_first].ple) ++I.ple_first;
    if (I.ple_table != nullptr) {
        I.f.random_access(*I.ple_table);
    }
    I.ms = moe_alloc();
    if (o.cpu_experts > 0 && o.expert_vram_mib > 0) moe_use_cpu(I.ms, o.cpu_experts);
    if (o.count_experts || o.adapt_experts) I.counts = dalloc<unsigned long long>(I.L.size() * kExperts);
    I.hcs = hc_alloc();
    const size_t P = std::max(o.prefill_chunks, 1), ntap = std::max<size_t>(o.taps.size(), 1);
    // a group's MoE runs over up to four adjacent chunks at a time (lent to experts between groups past the first)
    I.mc = moe_chunk_alloc((int)std::min<size_t>(P, 4) * kChunk);
    I.gcap = (int)P;
    I.cb = {dalloc<int32_t>(P * kChunk),         dalloc<StepRows>(P * Impl::CW),
            dalloc<StepRows>(P + Impl::kSplits), dalloc<uint8_t>(std::max<size_t>(P * kChunk * 16 * I.ple_rb, 1)),
            dalloc<float>(P * kChunk * HCD),     dalloc<float>(P * kChunk * NE),
            dalloc<float>(P * kChunk * 512),     dalloc<float>(P * kChunk * NE),
            dalloc<float>(P * kChunk * NE),      dalloc<float>(P * kChunk * ntap * NE)};
    I.use_chunk(0);
    for (auto& c : I.cs) {
        ck(cudaMallocHost(&c.tok, kChunk * sizeof(int32_t)), "pinned");
        ck(cudaMallocHost(&c.rows, Impl::CW * sizeof(StepRows)), "pinned");
        ck(cudaMallocHost(&c.all, sizeof(StepRows)), "pinned");
        ck(cudaMallocHost(&c.ple, std::max<size_t>((size_t)kChunk * 16 * I.ple_rb, 1)), "pinned");
        ck(cudaEventCreateWithFlags(&c.copied, cudaEventDisableTiming), "event");
    }
    I.qkvz_c = dalloc<float>((size_t)kChunk * QKVZ);
    I.convout_c = dalloc<float>((size_t)kChunk * QKV);
    I.bab_c = dalloc<float>((size_t)kChunk * 2 * VH);
    I.gdo_c = dalloc<float>((size_t)kChunk * VH * HD);
    I.proj_c = dalloc<float>((size_t)kChunk * NE);
    I.qg_c = dalloc<float>((size_t)kChunk * AH * 2 * AD);
    I.kk_c = dalloc<float>((size_t)kChunk * AKV * AD);
    I.vv_c = dalloc<float>((size_t)kChunk * AKV * AD);
    I.iqb_c = dalloc<float>((size_t)kChunk * IH * ID);
    I.ikb_c = dalloc<float>((size_t)kChunk * ID);
    I.attn_c = dalloc<float>((size_t)kChunk * AH * AD);
    {
        uint64_t scr = 0;
        for (const auto& l : I.L)
            for (const Weight* w : {&l.ba, &l.iq, &l.ik})
                if (w->type == (int)TensorType::BF16) scr = std::max(scr, mmbg_scratch_floats(w->rows, w->K, Impl::CW));
        I.bscr_c = dalloc<float>(std::max<uint64_t>(scr, 1));
    }
    I.xh = dalloc<uint2>((size_t)Impl::CW * 2 * (4096 / 16) * 32);
    I.xb_f = dalloc<uint4>(Impl::CW * bact_bytes(NE) / 16);
    I.hcc = hc_chunk_alloc(kChunk);
    if (o.prefill_chunks > 1) {
        for (auto& g : I.gstage) {
            g.c.resize(P + Impl::kSplits);
            for (auto& c : g.c) {
                ck(cudaMallocHost(&c.tok, kChunk * sizeof(int32_t)), "pinned");
                ck(cudaMallocHost(&c.rows, Impl::CW * sizeof(StepRows)), "pinned");
                ck(cudaMallocHost(&c.all, sizeof(StepRows)), "pinned");
            }
            ck(cudaMallocHost(&g.ple, std::max<size_t>((size_t)o.prefill_chunks * kChunk * 16 * I.ple_rb, 1)),
               "pinned");
            ck(cudaEventCreateWithFlags(&g.copied, cudaEventDisableTiming), "event");
        }
        if (o.adapt_experts) {
            const uint64_t slot = moe_expert_bytes(I.f.need("blk.0.ffn_gate_exps.weight").type == TensorType::IQ4_NL);
            auto carve = [&](void* p, uint64_t bytes) {
                for (uint64_t at = 0; at + slot <= bytes; at += slot) I.pool.push_back(static_cast<uint8_t*>(p) + at);
            };
            uint64_t most = 0;  // the staging buffer's size
            for (const auto& l : I.L) most = std::max(most, l.moe.host_bytes);
            carve(I.staging, most - most % slot);
            // past the first chunk's rows (a lone chunk's own)
            const size_t c0 = kChunk, fb = (P - 1) * kChunk * sizeof(float);
            carve(I.cb.res + c0 * HCD, fb * HCD), carve(I.cb.mixed + c0 * NE, fb * NE);
            carve(I.cb.moey + c0 * NE, fb * NE), carve(I.cb.ple + c0 * NE, fb * NE);
            carve(I.cb.tap + c0 * ntap * NE, fb * ntap * NE);
            for (const auto& [p, b] : moe_chunk_tail(I.mc)) carve(p, b);
            I.lent.assign(I.pool.size(), Impl::Lent{});
        }
    }
    std::vector<QsaScratch> sc;
    for (int sl = 0; sl < o.slots; ++sl) sc.push_back(qsa_alloc(I.ctx_of(sl)));
    for (int il = 0; il < 40; ++il) {
        const bool r = I.L[il].recr;
        I.qkvz.push_back(r ? dalloc<float>(MAXT * QKVZ) : nullptr);
        I.convout.push_back(r ? dalloc<float>(MAXT * QKV) : nullptr);
        I.bab.push_back(r ? dalloc<float>(MAXT * 2 * VH) : nullptr);
        I.conv_state.push_back(r ? dalloc<float>((size_t)o.slots * 3 * QKV) : nullptr);
        I.S.push_back(r ? dalloc<float>((size_t)o.slots * VH * HD * HD) : nullptr);
        QsaSessions q;
        for (int sl = 0; sl < o.slots && !r; ++sl) {
            q.sc[sl] = sc[sl];
            q.pooled[sl] = dalloc<uint8_t>((size_t)(I.ctx_of(sl) / IGROUP + 1) * ID);
            q.ring[sl] = dalloc<float>((size_t)qsa::RING * ID);
        }
        I.qs.push_back(q);
    }
    I.alloc_kv(o.vram_cells > 0 && o.vram_cells < o.max_ctx ? o.vram_cells : o.max_ctx);
}

void Engine::fit_vram(uint64_t keep_free, int up_to) {
    Impl& I = *p_;
    for (const auto& se : I.ses)
        if (se.reached > 0) throw std::runtime_error("engine: fit_vram before the first step");
    int layers = 0;
    for (const auto& l : I.L) layers += l.recr ? 0 : 1;
    ck(cudaFree(I.kv_mem), "free");
    I.kv_mem = nullptr;
    size_t fr = 0, total = 0;
    ck(cudaMemGetInfo(&fr, &total), "memory");
    // VRAM a cell takes in every QSA layer, for each session that grows with the first (short sessions: their rings)
    const uint64_t cell = (uint64_t)layers * 2 * AKV * qsa::KVROW;
    const bool shorts = I.opt.aux_ctx > 0;
    const uint64_t per = cell * (shorts ? 1 : I.opt.slots);
    uint64_t fixed = 0;
    for (int sl = 1; sl < I.opt.slots && shorts; ++sl) fixed += cell * I.ring_of(sl, I.opt.max_ctx);
    const uint64_t keep = keep_free + fixed + (2u << 20);  // and the allocation's last page
    const int64_t room = fr > keep ? (int64_t)((fr - keep) / per) : 0;
    const int cells = (int)std::min<int64_t>({room, (int64_t)up_to, (int64_t)I.opt.max_ctx});
    if (cells < kMinVramCells)
        throw std::runtime_error("engine: no room for the K/V with " + std::to_string(keep_free >> 20) +
                                 " MiB of VRAM kept free");
    I.drop_host_kv(cells);
    I.alloc_kv(cells);
}
int Engine::vram_cells() const {
    for (size_t il = 0; il < p_->L.size(); ++il)
        if (!p_->L[il].recr) return p_->qs[il].kv[0].ring;
    return 0;
}

Engine::~Engine() = default;

int Engine::session_ctx(int slot) const {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    return p_->ctx_of(slot);
}
int Engine::n_vocab() const {
    return p_->V;
}
int Engine::pos(int slot) const {
    return p_->ses.at(slot).position;
}

void Engine::forward_device(const int32_t* tokens, int T) {
    p_->run1(tokens, T, Recur::Step);
}
void Engine::verify(const int32_t* tokens, int T) {
    p_->run1(tokens, T, Recur::Verify);
}
void Engine::accept(int n) {
    const int ns[MAXS] = {n};
    p_->accept(ns);
}
void Engine::step_batch(const int32_t* const* tokens, const int* T, bool verify) {
    p_->run(tokens, T, verify ? Recur::Verify : Recur::Step);
}
void Engine::accept_batch(const int* n) {
    p_->accept(n);
}
void Engine::topn(float* vals, int32_t* ids) {
    Impl& I = *p_;
    constexpr int K = 32;
    op_topn(I.logits, I.V, I.window_T, I.topscr, I.topv, I.topi, I.st);
    ck(cudaMemcpyAsync(I.h_topv, I.topv, (size_t)I.window_T * K * sizeof(float), cudaMemcpyDeviceToHost, I.st), "topn");
    ck(cudaMemcpyAsync(I.h_topi, I.topi, (size_t)I.window_T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, I.st),
       "topn");
    ck(cudaStreamSynchronize(I.st), "topn");
    std::memcpy(vals, I.h_topv, (size_t)I.window_T * K * sizeof(float));
    std::memcpy(ids, I.h_topi, (size_t)I.window_T * K * sizeof(int32_t));
}
void Engine::save(int slot, int id) {
    Impl& I = *p_;
    if (slot < 0 || slot >= I.slots) throw std::runtime_error("engine: no such session");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a checkpoint");
    I.copy_state(slot, I.ckpt_buf(slot, id), true);
    Impl::Checkpoint& c = I.ckpt[{slot, id}];
    c.position = I.ses[slot].position;
    c.history = I.ses[slot].history;
    ck(cudaStreamSynchronize(I.st), "checkpoint");
}
void Engine::restore(int slot, int id) {
    Impl& I = *p_;
    const auto it = I.ckpt.find({slot, id});
    if (it == I.ckpt.end()) throw std::runtime_error("engine: no such checkpoint");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a restore");
    const Impl::Checkpoint& c = it->second;
    I.copy_state(slot, c.buf, false);
    Impl::Session& se = I.ses[slot];
    // a VRAM ring slot of a cell the session reads again may hold a later cell (any written up to `reached`, the
    // furthest ever): those cells come back from the host copy, in at most two runs of slots
    for (auto& q : I.qs) {
        const KvCache& kv = q.kv[slot];
        if (kv.hk == nullptr) continue;
        const size_t rb = (size_t)AKV * qsa::KVROW;
        for (int lo = std::max(0, c.position - (kv.ring - MAXT)), hi = std::min(c.position, se.reached - kv.ring);
             lo < hi;) {
            const int n = std::min(hi - lo, kv.ring - lo % kv.ring);
            for (auto [d, h] : {std::pair{kv.k, kv.hk}, std::pair{kv.v, kv.hv}})
                ck(cudaMemcpyAsync(d + (size_t)(lo % kv.ring) * rb, h + (size_t)lo * rb, n * rb,
                                   cudaMemcpyDeviceToDevice, I.st),
                   "ring refill");
            lo += n;
        }
    }
    se.position = c.position;
    se.history = c.history;
    ck(cudaStreamSynchronize(I.st), "restore");
}
void Engine::argmax(int32_t* out) {
    Impl& I = *p_;
    op_argmax(I.logits, I.V, I.window_T, I.amscr, I.amax, I.st);
    ck(cudaMemcpyAsync(I.h_amax, I.amax, I.window_T * sizeof(int32_t), cudaMemcpyDeviceToHost, I.st), "argmax");
    ck(cudaStreamSynchronize(I.st), "argmax");
    std::memcpy(out, I.h_amax, I.window_T * sizeof(int32_t));
}
std::vector<uint64_t> Engine::expert_counts() const {
    if (p_->counts == nullptr) throw std::runtime_error("engine: expert_counts without count_experts");
    std::vector<uint64_t> c(p_->L.size() * kExperts);
    ck(cudaStreamSynchronize(p_->st), "counts");
    ck(cudaMemcpy(c.data(), p_->counts, c.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "counts");
    return c;
}

int Engine::adapt_experts(int max_swaps) {
    Impl& I = *p_;
    if (!I.opt.adapt_experts || I.counts == nullptr) return 0;
    // a score halves in about seven calls; a host expert moves in only when it beats the one it replaces by a margin
    // the counting noise does not explain (about three standard deviations of a Poisson count, and a fifth more): a
    // call sees about one use of a typical expert, so smaller margins traded experts back and forth at every call
    constexpr double kDecay = 0.9;
    auto beats = [](double out, double in) {
        return out > 1.2 * in + 1.0 && (out - in) * (out - in) > 9.0 * (out + in);
    };
    const std::vector<uint64_t> c = expert_counts();
    if (I.score.empty()) I.score.assign(c.size(), 0.0), I.last_counts.assign(c.size(), 0);
    for (size_t i = 0; i < c.size(); ++i) {
        I.score[i] = I.score[i] * kDecay + (double)(c[i] - I.last_counts[i]);
        I.last_counts[i] = c[i];
    }
    struct Swap {
        double gain;
        int l, a, b;
    };
    std::vector<Swap> sw;
    for (int l = 0; l < (int)I.L.size(); ++l) {
        const MoeWeights& w = I.L[l].moe;
        if (w.home == nullptr) continue;
        const double* sc = I.score.data() + (size_t)l * kExperts;
        std::vector<int> in, out;
        for (int e = 0; e < kExperts; ++e) (moe_in_vram(w, e) ? in : out).push_back(e);
        std::sort(in.begin(), in.end(), [&](int x, int y) { return sc[x] < sc[y]; });
        std::sort(out.begin(), out.end(), [&](int x, int y) { return sc[x] > sc[y]; });
        for (size_t k = 0; k < std::min(in.size(), out.size()) && beats(sc[out[k]], sc[in[k]]); ++k)
            sw.push_back({sc[out[k]] - sc[in[k]], l, in[k], out[k]});
    }
    std::sort(sw.begin(), sw.end(), [](const Swap& x, const Swap& y) { return x.gain > y.gain; });
    if ((int)sw.size() > max_swaps) sw.resize(max_swaps);
    std::vector<char> touched(I.L.size(), 0);
    for (const Swap& x : sw) {
        if (moe_loaned(I.L[x.l].moe, x.b))
            for (Impl::Lent& y : I.lent)
                if (y.l == x.l && y.e == x.b) {
                    moe_unloan(I.L[x.l].moe, x.b);
                    y = Impl::Lent{};
                }
        moe_swap(I.L[x.l].moe, x.a, x.b, I.st);
        touched[x.l] = 1;
    }
    // the lent slots: the host experts that score best across the layers, a held one replaced when a candidate beats it
    // as a swap would (at most max_swaps copies)
    if (!I.pool.empty()) {
        std::vector<std::pair<double, int>> cand;  // (score, layer * kExperts + expert) of host experts not on loan
        for (int l = 0; l < (int)I.L.size(); ++l)
            for (int e = 0; e < kExperts && I.L[l].moe.home != nullptr; ++e)
                if (!moe_in_vram(I.L[l].moe, e) && !moe_loaned(I.L[l].moe, e))
                    cand.push_back({I.score[(size_t)l * kExperts + e], l * kExperts + e});
        std::sort(cand.begin(), cand.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        std::vector<int> slots(I.lent.size());
        for (size_t k = 0; k < slots.size(); ++k) slots[k] = (int)k;
        auto held = [&](int k) {
            const Impl::Lent& x = I.lent[k];
            return x.l < 0 ? -1.0 : I.score[(size_t)x.l * kExperts + x.e];
        };
        std::sort(slots.begin(), slots.end(), [&](int x, int y) { return held(x) < held(y); });
        int copies = 0;
        for (size_t k = 0; k < slots.size() && k < cand.size() && copies < max_swaps; ++k) {
            const double hs = held(slots[k]);
            if (!beats(cand[k].first, std::max(hs, 0.0))) break;
            Impl::Lent& x = I.lent[slots[k]];
            if (x.l >= 0) {
                moe_unloan(I.L[x.l].moe, x.e);
                touched[x.l] = 1;
            }
            x = Impl::Lent{cand[k].second / kExperts, cand[k].second % kExperts};
            moe_loan(I.L[x.l].moe, x.e, I.pool[slots[k]], I.st);
            touched[x.l] = 1;
            ++copies;
        }
    }
    for (size_t l = 0; l < I.L.size(); ++l)
        if (touched[l]) moe_commit(I.L[l].moe, I.st);
    return (int)sw.size();
}

void expert_options_from_env(EngineOptions& o) {
    if (const char* v = std::getenv("Q4_EXPERT_VRAM_MIB")) o.expert_vram_mib = std::atoi(v);
    if (const char* v = std::getenv("Q4_EXPERT_PROFILE")) o.expert_profile = v;
    if (const char* v = std::getenv("Q4_PREFILL_CHUNKS")) o.prefill_chunks = std::atoi(v);
    if (const char* v = std::getenv("Q4_EXPERT_ADAPT")) o.adapt_experts = std::atoi(v) != 0;
    if (const char* v = std::getenv("Q4_AUX_CTX")) o.aux_ctx = std::atoi(v);
    if (const char* v = std::getenv("Q4_CPU_EXPERTS")) o.cpu_experts = std::atoi(v);
    if (const char* v = std::getenv("Q4_ATTN_TOK")) o.attn_tok = std::atoi(v);
}

const float* Engine::taps() const {
    return p_->tapbuf;
}
void Engine::prefill_chunk(int slot, const int32_t* tokens, int n) {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    p_->chunk(slot, tokens, n);
}
const float* Engine::chunk_taps() const {
    return p_->tap_c;
}
void Engine::prefill_group(int slot, const int32_t* tokens, int n, const int* snaps, const int* ids, int ns) {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    p_->group(slot, tokens, n, snaps, ids, ns);
}
int Engine::group_chunks() const {
    return p_->staging == nullptr ? 1 : p_->gcap;
}
void Engine::prestage_group(int slot, const int32_t* tokens, int n) {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    p_->prestage(slot, tokens, n);
}
const float* Engine::group_taps(int row) const {
    const Impl& I = *p_;
    if (row < 0 || row >= I.gat.back()) throw std::runtime_error("engine: no such row in the last group");
    return I.cb.tap + (size_t)row * std::max<size_t>(I.opt.taps.size(), 1) * NE;
}
int Engine::group_plan(size_t left, int chunks, const int* snaps, int ns, int* starts) {
    const int n = (int)(std::min<size_t>(left, (size_t)chunks * kChunk) / MAXT * MAXT);
    if (n < kMinChunk) return 0;
    int at = 0, k = 0;
    for (int s = 0; at < n; ++k) {
        if (starts != nullptr) starts[k] = at;
        while (s < ns && snaps[s] <= at) ++s;
        at = std::min({n, at + kChunk, s < ns ? snaps[s] : n});
    }
    if (starts != nullptr) starts[k] = at;
    return at;
}
cudaStream_t Engine::stream() const {
    return p_->st;
}
DeviceTable Engine::token_embedding() const {
    return DeviceTable{p_->embd.d, p_->embd.type, p_->embd_rb};
}
float Engine::last_gpu_ms() const {
    float a = 0.0f, b = 0.0f;
    ck(cudaEventSynchronize(p_->ev[3]), "sync");
    ck(cudaEventElapsedTime(&a, p_->ev[0], p_->ev[1]), "elapsed");
    ck(cudaEventElapsedTime(&b, p_->ev[2], p_->ev[3]), "elapsed");
    return a + b;
}

void Engine::forward(const int32_t* tokens, int T, float* logits) {
    p_->run1(tokens, T, Recur::Step);
    ck(cudaMemcpyAsync(logits, p_->logits, (size_t)T * p_->V * sizeof(float), cudaMemcpyDeviceToHost, p_->st),
       "logits");
    ck(cudaStreamSynchronize(p_->st), "sync");
}

void Engine::reset() {
    for (int sl = 0; sl < p_->slots; ++sl) reset(sl);
}
void Engine::reset(int slot) {
    Impl& I = *p_;
    if (slot < 0 || slot >= I.slots) throw std::runtime_error("engine: no such session");
    for (auto [p, n] : I.state_of(slot)) ck(cudaMemsetAsync(p, 0, n * sizeof(float), I.st), "reset");
    ck(cudaStreamSynchronize(I.st), "reset");
    for (auto it = I.ckpt.begin(); it != I.ckpt.end();)
        if (it->first.first == slot) {
            I.spare_ckpt.push_back(it->second.buf);
            it = I.ckpt.erase(it);
        } else {
            ++it;
        }
    I.ses[slot] = Impl::Session{};
    I.mode = Recur::Step;
}

}  // namespace q4
