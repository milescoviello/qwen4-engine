#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"
#include "gguf.hpp"
#include "hcmix.cuh"
#include "mmb.cuh"
#include "mmg.cuh"
#include "mmq.cuh"
#include "mmv.cuh"
#include "moe.cuh"
#include "mq5.cuh"
#include "mq6.cuh"
#include "ops.cuh"
#include "qsa.cuh"
#include "quant.cuh"
#include "rows.hpp"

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

/// A matrix ready for its kernel: tiled for IQ4_XS / IQ4_NL / Q5_K / Q6_K / Q8_0, as stored for BF16 and F32.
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
    Weight embd, head, ohn, ohd, ohu;
    uint64_t embd_rb = 0;  // bytes per embedding row
    const TensorInfo* ple_table = nullptr;
    std::unique_ptr<RowReader> ple_reader;  // the table's rows, read from the file
    uint64_t ple_rb = 0;                    // bytes per PLE table row
    int ple_type = 0;
    std::vector<int64_t> ple_mult, ple_off, ple_vs;
    int64_t eos = 248044;
    int V = 0;
    cudaStream_t st = nullptr, side[2] = {};
    cudaEvent_t forked = nullptr, joined[2] = {};
    cudaEvent_t ev[4] = {};  // around the last step's two graphs

    QAct qa;
    BAct ba;
    float *bscratch, *res, *loinj, *mixed, *out, *gdo, *qg, *kk, *vv, *iqb, *ikb, *attn, *logits, *ple_e, *ple_k,
        *ple_kn, *ple_qn, *ple_v, *ple_g, *ple_gv, *ple_gvn, *tapbuf, *apart, *amscr;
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
    cudaGraphExec_t graphs[2][2][MAXT + 1][MAXS + 1] = {}, commit_graph = nullptr;
    Recur mode = Recur::Step;
    int slots = 1, window_T = 0, window_active = 1;  // sessions; rows of the last step and the sessions they came from
    struct Session {
        int position = 0, window_start = 0, window_T = 0, reached = 0;  // reached: the furthest position written
        std::vector<int32_t> history;
    };
    std::vector<Session> ses;
    // with host K/V: the cells of each session pinned so far, in blocks of kHostStep (the copies have address space
    // for the most cells a session may hold but are pinned a block at a time as the session grows, so a short session
    // leaves the RAM to the page cache, and a session that shrinks gives it back)
    std::vector<int> host_cells;
    static constexpr int kHostStep = 1 << 16;  // cells (a whole number of 4 KB pages of K/V rows)
    // the sessions' VRAM, one allocation: each open session's selection scratch, pooled keys and K/V ring
    uint8_t* smem = nullptr;
    std::vector<int> caps;     // the cells each session holds (0: closed)
    bool resizable = false;    // sizes set by layout(), every cell also in host memory
    uint64_t budget = 0;       // VRAM for the sessions' memory (fit_vram)
    int vram_most = 0;         // the most K/V cells a session keeps in VRAM (fit_vram)
    uint32_t* hits = nullptr;  // tokens routed to each (layer, expert) since load
    int cap(int sl) const { return caps[sl]; }
    static size_t up256(size_t n) { return (n + 255) / 256 * 256; }
    size_t qsa_layers() const {
        size_t n = 0;
        for (const auto& l : L) n += l.recr ? 0 : 1;
        return n;
    }
    // VRAM a session of `cells` takes besides its K/V: its selection scratch and every QSA layer's pooled keys
    size_t fixed_bytes(int cells) const {
        return cells == 0
                   ? 0
                   : qsa_scratch_bytes(cells) + qsa_layers() * (up256((size_t)(cells / IGROUP + 1) * ID) +
                                                                (cache_pools > 0 ? stage_cache_bytes(cache_pools) : 0));
    }
    size_t ring_bytes(int ring) const { return qsa_layers() * 2 * up256((size_t)ring * AKV * qsa::KVROW); }
    // each session's VRAM K/V cells for sizes `cells` within the budget: the sessions with hot set as evenly as their
    // sizes allow (the smallest wants first, each up to an even share of what is left), the others the fewest
    std::vector<int> rings(const std::vector<int>& cells, const std::vector<char>& hot) const {
        const int n = opt.slots;
        int64_t room = (int64_t)budget;
        const uint64_t own = resizable ? state_floats() * sizeof(float) + session_extra : 0;  // an open session's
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
    // the sessions' VRAM for their sizes caps and K/V rings `ring`, zeroed; host copies of the sessions with fewer
    // VRAM cells than cells (all open ones when resizable), their address space reserved here and pinned by host_need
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
    // the most cells any session may hold
    int span() const { return std::max(opt.max_ctx, opt.aux_ctx); }
    // address space for every cell a session may hold (the device reads them at their host addresses)
    void map_host(KvCache& c) const {
        if (c.hk != nullptr) return;
        const size_t bytes = (size_t)span() * AKV * qsa::KVROW;
        for (uint8_t** hp : {&c.hk, &c.hv}) {
            void* h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (h == MAP_FAILED) throw std::runtime_error("engine: no address space for the host K/V");
            *hp = static_cast<uint8_t*>(h);
        }
    }
    // all of a session's cells in VRAM, before its first step: no host copies (their address space given back)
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
    // cells [lo, hi) from `from` to `to`, each at its own slot or, in a ring of `ring` cells (0: none), at cell % ring;
    // split where a host copy's pinned blocks meet (each block is registered alone, and a copy may not span two)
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
    // session sl's pinned blocks past the one holding cell keep - 1 given back to the system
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

    // a session's checkpointed state: (device pointer, floats) pieces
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
    // each session's recurrent states (every GDN layer's conv inputs and delta-rule state, the PLE history) in a block
    // of its own: a resizable engine allocates it when the session opens and frees it when it closes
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
    int cache_pools = 0;  // Q4_STAGE_CACHE: host pools each session caches in VRAM per QSA layer (a power of 2; 0:
                          // none)  // VRAM an open session takes elsewhere (the drafter's ring), resizable engines
    // the floats of a checkpoint of session sl: every piece of its state, the QSA layers' raw-key rings included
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
    std::vector<int> tap_slot;  // per layer: its row in a tap, or -1
    MoeScratch ms;
    HcScratch hcs;
    // per GDN layer the window's inputs stay until the next step, for a commit: qkv/gate rows, conv outputs,
    // beta/alpha; the recurrent states hold one per session
    std::vector<float*> qkvz, convout, bab;
    std::vector<SlotPtrs> conv_state, S;  // per GDN layer
    SlotPtrs ple_hist;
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
    QAct qc{};  // with Q4_CHUNK_INT8: the chunk's activations as int8 (one scale per 32) for the Q8_0 matmuls
    bool chunk_int8 = std::getenv("Q4_CHUNK_INT8") != nullptr;
    float* q5sums;  // their activation sums for the Q5_K matmuls
    uint4* xb_f;
    StepRows* rows_all = nullptr;
    HcChunkScratch hcc;
    MoeChunk mc;
    cudaGraphExec_t chunk_graph[Engine::kChunk / 64 + 1] = {};  // by chunk size / 64

    explicit Impl(const EngineOptions& o) : f(o.gguf), opt(o) {}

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
                                   : t.type == TensorType::Q8_0   ? tiled_q8_bytes(w.rows, w.K)
                                                                  : tiled_q6k_bytes(w.rows, w.K);
            w.d = dalloc<uint8_t>(bytes);
            if (t.type == TensorType::IQ4_XS)
                tile_iq4xs(raw, w.rows, w.K, w.d, st);
            else if (t.type == TensorType::IQ4_NL)
                tile_iq4nl(raw, w.rows, w.K, w.d, st);
            else if (t.type == TensorType::Q5_K)
                tile_q5k(raw, w.rows, w.K, w.d, st);
            else if (t.type == TensorType::Q8_0)
                tile_q8(raw, w.rows, w.K, w.d, st);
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
               w.type == (int)TensorType::Q5_K || w.type == (int)TensorType::Q6_K || w.type == (int)TensorType::Q8_0;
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
        else if (w.type == (int)TensorType::Q8_0)
            mmv_q8(w.d, w.rows, w.K, qa, y, s);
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

    // the step's n-gram rows, as stored, from the host table through pinned memory to the device (the next part
    // dequantizes them)
    void ple_gather(const StepRows& R, int T, uint8_t* raw) {
        ple_rows(R, T, raw);
        ck(cudaMemcpyAsync(ple_raw, raw, (size_t)T * 16 * ple_rb, cudaMemcpyHostToDevice, st), "ple upload");
    }
    // the 16 n-gram rows of the token at x(n - 1), where x(i) is the session's token i: it hashed with the one or two
    // before it, a token before the last end token reading as the end token (so only the end token's place among the
    // two matters)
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
    // T tokens' 16 n-gram rows each, as stored, into raw (host), read from the file all at once so those not in the
    // page cache load together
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
    // the rows a window of these n tokens after session sl's context will read, requested now (not waited on), so
    // they are in the page cache or on their way by the step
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

    // window w of the chunk: the buffers the window ops read and write
    void chunk_window(int w) {
        res = res_c + (size_t)w * MAXT * HCD;
        mixed = mixed_c + (size_t)w * MAXT * NE;
        loinj = loinj_c + (size_t)w * MAXT * 512;
        ple_e = ple_c + (size_t)w * MAXT * NE;
        rows = rows_c + w;
    }
    // x [chunk][K] quantized a window at a time (int8, the chunk matmuls' input)
    void chunk_fp16(const float* x, int K, int C) {
        prep_h(x, C, K, xh, st);
        if (chunk_int8) quantize_chunk(x, C, K, qc, st);
    }
    // y = w . x over the chunk from the activations of the last chunk_quant (IQ4_XS, Q5_K: fp16 tensor cores, equal to
    // the window kernels up to rounding) or prep_bf16_chunk (BF16)
    void chunk_apply(const Weight& w, float* y, int C) {
        if (w.type == (int)TensorType::IQ4_XS)
            mmh_iq4xs(w.d, w.rows, w.K, xh, C / MAXT, y, st);
        else if (w.type == (int)TensorType::IQ4_NL)
            mmh_iq4nl(w.d, w.rows, w.K, xh, C / MAXT, y, st);
        else if (w.type == (int)TensorType::Q5_K)
            mmh_q5k(w.d, w.rows, w.K, xh, C / MAXT, q5sums, y, st);
        else if (w.type == (int)TensorType::Q8_0 && chunk_int8)
            mmq_q8_int8(w.d, w.rows, w.K, qc, C / MAXT, y, st);  // int8 tensor cores, 8-bit activations
        else if (w.type == (int)TensorType::Q8_0)
            mmh_q8(w.d, w.rows, w.K, xh, C / MAXT, y, st);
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
            op_attention(qg_c + t0 * AH * 2 * AD, qs[il], R, MAXT, slots, MAXT, apart, attn_c + t0 * AH * AD, st,
                         false);
        }
        chunk_fp16(attn_c, AH * AD, C);
        chunk_apply(l.wo, proj_c, C);
    }
    // a full chunk of one session, a layer at a time: the mixes, projections, GDN and MoE over the whole chunk (each
    // weight read once), PLE and the QSA kernels a 16-token window at a time; the last window's head
    void chunk_body(int C) {
        const int cw = C / MAXT;
        float *r0 = res, *m0 = mixed, *l0 = loinj, *p0 = ple_e;
        StepRows* s0 = rows;
        const int ntap = (int)opt.taps.size();
        op_embed(embd.d, embd.type, embd_rb, tok_c, C, res_c, st);
        if (ple_table != nullptr) op_ple_rows(ple_raw_c, ple_rb, ple_type, C, ple_c, st);
        for (int il = 0; il < (int)L.size(); ++il) {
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
            moe_forward_chunk(l.moe, mixed_c, C, mc, moey_c, st);
        }
        // the whole-chunk mixes leave each token's inject logits at a stride of the matrix's rows
        chunk_window(cw - 1);
        const int fr = (int)L.back().hcfdi.rows;
        op_hc_combine(res, moey_c + (size_t)(cw - 1) * MAXT * NE, loinj_c + (size_t)(cw - 1) * MAXT * fr + LR, fr, MAXT,
                      st);
        hc(ohn, ohd, ohu, MAXT);
        matmul(head, mixed, MAXT, logits);
        res = r0, mixed = m0, loinj = l0, ple_e = p0, rows = s0;
    }

    // a chunk of C tokens of session sl
    void chunk(int sl, const int32_t* tokens, int C) {
        if (mode == Recur::Verify) throw std::runtime_error("engine: accept() the verified window before a prefill");
        if (C < Engine::kMinChunk || C > Engine::kChunk || C % 64 != 0)
            throw std::runtime_error("engine: a chunk is a multiple of 64 tokens, kMinChunk to kChunk");
        Session& se = ses[sl];
        if (se.position + C > cap(sl)) throw std::runtime_error("engine: past the session's cells");
        host_need(sl, se.position + C);
        const int cw = C / MAXT;
        ChunkStage& c = cs[cstage];
        cstage ^= 1;
        ck(cudaEventSynchronize(c.copied), "chunk staging");
        se.window_start = se.position;
        se.history.insert(se.history.end(), tokens, tokens + C);
        std::memcpy(c.tok, tokens, C * sizeof(int32_t));
        for (int w = 0; w < cw; ++w) {
            StepRows& R = c.rows[w];
            R = StepRows{};
            R.T[sl] = MAXT;
            R.pos[sl] = se.position + w * MAXT;
            R.ahead[sl] = C - (w + 1) * MAXT;
            for (int s = 0, r = 0; s < MAXS; ++s) R.r0[s] = r, r += R.T[s];
            for (int t = 0; t < MAXT; ++t) R.rpos[t] = R.pos[sl] + t, R.rslot[t] = sl;
            if (ple_table != nullptr) ple_rows(R, MAXT, c.ple + (size_t)w * MAXT * 16 * ple_rb);
        }
        *c.all = StepRows{};
        c.all->T[sl] = C;
        c.all->pos[sl] = se.position;
        for (int s = 0, r = 0; s < MAXS; ++s) c.all->r0[s] = r, r += c.all->T[s];
        ck(cudaMemcpyAsync(tok_c, c.tok, C * sizeof(int32_t), cudaMemcpyHostToDevice, st), "tokens");
        ck(cudaMemcpyAsync(rows_c, c.rows, cw * sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
        ck(cudaMemcpyAsync(rows_all, c.all, sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
        if (ple_table != nullptr)
            ck(cudaMemcpyAsync(ple_raw_c, c.ple, (size_t)C * 16 * ple_rb, cudaMemcpyHostToDevice, st), "ple upload");
        ck(cudaEventRecord(c.copied, st), "chunk staging");
        cudaGraphExec_t& graph = chunk_graph[C / 64];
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
        op_attention(qg, qs[il], rows, T, slots, (T + window_active - 1) / window_active, apart, attn, st);
        prep(l.wo, attn, T, st);  // the output projection runs inside the next mix
    }

    // a step of session s's tokens[s][0..Ts[s]) for every s, as rows in session order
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
    // the two graphs of a step of T rows from `active` sessions in mode mi (0 step, 1 verify), captured from body()
    // under that mode (the attention's tiles are sized for the rows a session has)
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

    void build_commit() {
        if (commit_graph != nullptr) return;
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        commit_body();
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&commit_graph, g, 0), "instantiate");
        cudaGraphDestroy(g);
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
        build_commit();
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
            const Weight& po = l.recr ? l.sout : l.wo;
            if (four_bit(po)) {
                hc(l.hcfn, l.hcfdi, l.hcfup, T, &po, (int)l.hcadi.rows, 0, l.moe.router,
                   (size_t)kMats * kHidden * sizeof(float));
            } else {
                // the mix fuses only 4-bit output projections: this one first, added into the streams the same way
                apply(po, out, st);
                op_hc_combine(res, out, loinj + LR, (int)l.hcadi.rows, T, st);
                hc(l.hcfn, l.hcfdi, l.hcfup, T, nullptr, 0, 0, l.moe.router, (size_t)kMats * kHidden * sizeof(float));
            }
            moe_forward(l.moe, mixed, T, ms, nullptr, st);
        }
        if (part == 0) return;
        hc(ohn, ohd, ohu, T, nullptr, 0, (int)L.back().hcfdi.rows, head.d, wbytes(head));
        matmul(head, mixed, T, logits);
    }
    double ple_ms = 0.0;  // host time in ple_rows, all steps
};

namespace {

// the routed experts kept in host RAM: Q4_EXPERT_HOST_GB of them across the layers, the least used by
// Q4_EXPERT_HITS (uint32 [layer][expert] tokens routed, as q4engine's Q4_HITS_OUT writes); none when unset
std::vector<std::vector<char>> cold_experts(const GgufFile& f, int nl) {
    const char* gb = std::getenv("Q4_EXPERT_HOST_GB");
    if (gb == nullptr || std::atof(gb) <= 0) return {};
    const char* hp = std::getenv("Q4_EXPERT_HITS");
    if (hp == nullptr) throw std::runtime_error("engine: Q4_EXPERT_HOST_GB needs Q4_EXPERT_HITS (the experts' use)");
    std::ifstream in(hp, std::ios::binary);
    std::vector<uint32_t> h((size_t)nl * kExperts);
    if (!in.read(reinterpret_cast<char*>(h.data()), (std::streamsize)(h.size() * 4)))
        throw std::runtime_error("engine: Q4_EXPERT_HITS is not uint32 [layers][256]");
    std::vector<uint64_t> eb(nl);
    for (int il = 0; il < nl; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        eb[il] = expert_bytes(xfmt_of((int)f.need(b + "ffn_gate_exps.weight").type),
                              xfmt_of((int)f.need(b + "ffn_down_exps.weight").type));
    }
    std::vector<int> order(h.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return h[a] < h[b]; });
    const double want = std::atof(gb) * 1e9;
    double got = 0;
    int n = 0;
    std::vector<std::vector<char>> cold(nl, std::vector<char>(kExperts, 0));
    for (int i : order) {
        if (got >= want) break;
        cold[i / kExperts][i % kExperts] = 1;
        got += (double)eb[i / kExperts];
        ++n;
    }
    std::fprintf(stderr, "engine: %d routed experts (%.2f GB) in host RAM\n", n, got / 1e9);
    return cold;
}

}  // namespace

Engine::Engine(const EngineOptions& o) : p_(new Impl(o)) {
    Impl& I = *p_;
    if (const char* c = std::getenv("Q4_STAGE_CACHE")) {
        I.cache_pools = std::atoi(c);
        if (I.cache_pools < 0 || I.cache_pools > (1 << 16) || (I.cache_pools & (I.cache_pools - 1)) != 0)
            throw std::runtime_error("engine: Q4_STAGE_CACHE is a power of 2 up to 65536, or 0");
    }
    ck(cudaStreamCreate(&I.st), "stream");
    for (auto& e : I.ev) ck(cudaEventCreate(&e), "event");
    for (auto& s : I.side) ck(cudaStreamCreate(&s), "stream");
    ck(cudaEventCreateWithFlags(&I.forked, cudaEventDisableTiming), "event");
    for (auto& e : I.joined) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    const auto recr = I.f.get_ints("qwen4exp.attention.recurrent_layers");
    I.L.resize(40);
    const auto cold = cold_experts(I.f, 40);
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
            if (!Impl::int8_input(l.sout) || l.sout.rows != NE)
                throw std::runtime_error("engine: ssm_out must be a quantized matrix of 2048 rows: " + b);
        } else {
            l.wq = I.load(b + "attn_q.weight");
            l.wk = I.load(b + "attn_k.weight");
            l.wv = I.load(b + "attn_v.weight");
            l.wo = I.load(b + "attn_output.weight");
            if (!Impl::int8_input(l.wo) || l.wo.rows != NE)
                throw std::runtime_error("engine: attn_output must be a quantized matrix of 2048 rows: " + b);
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
            // the routed experts' gate and up in one format, their down in one, the shared expert's three in one
            const auto kind = [&](std::initializer_list<const char*> names) {
                const TensorType et = I.f.need(b + *names.begin()).type;
                for (const char* n : names)
                    if (I.f.need(b + n).type != et)
                        throw std::runtime_error("engine: " + b + n + " is not in its group's format");
                return xfmt_of((int)et);
            };
            mr.gu = kind({"ffn_gate_exps.weight", "ffn_up_exps.weight"});
            mr.dn = kind({"ffn_down_exps.weight"});
            mr.sh = kind({"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"});
            if (!cold.empty()) mr.cold = cold[il].data();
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
        l.moe = moe_prepare(mr, I.st);
        if (I.hits == nullptr) I.hits = dalloc<uint32_t>((size_t)I.L.size() * kExperts);
        l.moe.hits = I.hits + (size_t)il * kExperts;
        for (uint8_t* p : {g, u, dn, sg, su, sd, rt, srt}) cudaFree(p);
    }
    {
        const TensorInfo& t = I.f.need("token_embd.weight");
        I.embd.type = (int)t.type;
        I.embd.K = (int)t.shape[0];
        I.embd.rows = t.shape[1];
        I.embd_rb = t.bytes / (uint64_t)t.shape[1];
        // in mapped pinned host memory, not VRAM: a step reads only its tokens' rows (a few KB over the bus), and
        // the half GB goes to K/V cells instead
        void* h = nullptr;
        ck(cudaHostAlloc(&h, t.bytes, cudaHostAllocMapped | cudaHostAllocWriteCombined), "token_embd");
        std::memcpy(h, I.f.data(t), t.bytes);
        ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&I.embd.d), h, 0), "token_embd");
        I.f.release(t);
    }
    I.head = I.load("output.weight");
    I.ohn = I.load("output_hc_norm.weight");
    I.ohd = I.load("output_hc_down.weight");
    I.ohu = I.load("output_hc_up.weight");
    I.V = (int)I.head.rows;
    I.ple_table = I.f.find("per_layer_token_embd.weight");
    if (I.ple_table != nullptr) {
        const TensorType t = I.ple_table->type;
        if ((t != TensorType::Q5_0 && t != TensorType::Q8_0 && t != TensorType::BF16) ||
            I.ple_table->shape[0] * 16 != NE)
            throw std::runtime_error("engine: the PLE table must be Q5_0, Q8_0 or BF16 rows of 128 values");
        const BlockGeom g = block_geom(t);
        I.ple_rb = (uint64_t)(I.ple_table->shape[0] / g.elems * g.bytes);
        I.ple_type = (int)t;
        I.ple_reader =
            std::make_unique<RowReader>(I.f.path(*I.ple_table), I.f.file_offset(*I.ple_table), (uint32_t)I.ple_rb);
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
    I.ms = moe_alloc();
    I.hcs = hc_alloc();
    I.mc = moe_chunk_alloc();
    I.tok_c = dalloc<int32_t>(kChunk);
    I.rows_c = dalloc<StepRows>(Impl::CW);
    I.ple_raw_c = dalloc<uint8_t>(std::max<size_t>((size_t)kChunk * 16 * I.ple_rb, 1));
    for (auto& c : I.cs) {
        ck(cudaMallocHost(&c.tok, kChunk * sizeof(int32_t)), "pinned");
        ck(cudaMallocHost(&c.rows, Impl::CW * sizeof(StepRows)), "pinned");
        ck(cudaMallocHost(&c.all, sizeof(StepRows)), "pinned");
        ck(cudaMallocHost(&c.ple, std::max<size_t>((size_t)kChunk * 16 * I.ple_rb, 1)), "pinned");
        ck(cudaEventCreateWithFlags(&c.copied, cudaEventDisableTiming), "event");
    }
    I.res_c = dalloc<float>((size_t)kChunk * HCD);
    I.mixed_c = dalloc<float>((size_t)kChunk * NE);
    I.loinj_c = dalloc<float>((size_t)kChunk * 512);
    I.moey_c = dalloc<float>((size_t)kChunk * NE);
    I.ple_c = dalloc<float>((size_t)kChunk * NE);
    I.tap_c = dalloc<float>((size_t)kChunk * std::max<size_t>(o.taps.size(), 1) * NE);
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
    if (I.chunk_int8) {
        I.qc.frag = dalloc<uint4>((size_t)(Engine::kChunk / 16) * qact_frag_bytes(4096) / 16);
        I.qc.scale = dalloc<float4>((size_t)(Engine::kChunk / 16) * qact_scale_bytes(4096) / 16);
    }
    I.q5sums = dalloc<float>((size_t)Impl::CW * 4096 / 2);
    I.xb_f = dalloc<uint4>(Impl::CW * bact_bytes(NE) / 16);
    I.rows_all = dalloc<StepRows>(1);
    I.hcc = hc_chunk_alloc(kChunk);
    if (o.aux_ctx < 0 || o.aux_vram < 0) throw std::runtime_error("engine: aux_ctx and aux_vram are cells, 0 or more");
    I.resizable = o.resizable;
    I.caps.assign(o.slots, o.resizable ? 0 : o.max_ctx);
    for (int sl = 1; sl < o.slots && !o.resizable && o.aux_ctx > 0; ++sl) I.caps[sl] = o.aux_ctx;
    uint8_t* stage = dalloc<uint8_t>(stage_bytes());
    for (int il = 0; il < 40; ++il) {
        const bool r = I.L[il].recr;
        I.qkvz.push_back(r ? dalloc<float>(MAXT * QKVZ) : nullptr);
        I.convout.push_back(r ? dalloc<float>(MAXT * QKV) : nullptr);
        I.bab.push_back(r ? dalloc<float>(MAXT * 2 * VH) : nullptr);
        I.conv_state.emplace_back();
        I.S.emplace_back();
        QsaSessions q;
        q.stage = stage;
        for (int sl = 0; sl < o.slots && !r; ++sl) q.ring[sl] = dalloc<float>((size_t)qsa::RING * ID);
        I.qs.push_back(q);
    }
    I.state_mem.assign(o.slots, nullptr);
    for (int sl = 0; sl < o.slots && !o.resizable; ++sl) I.state_place(sl, dalloc<float>(I.state_floats()));
    std::vector<int> ring(o.slots);
    for (int sl = 0; sl < o.slots; ++sl) {
        ring[sl] = std::min(I.cap(sl), o.vram_cells > 0 ? o.vram_cells : I.cap(sl));
        if (sl > 0 && o.aux_vram > 0) ring[sl] = std::min(ring[sl], o.aux_vram);
    }
    I.place(ring);
}

void Engine::fit_vram(uint64_t keep_free, int up_to) {
    Impl& I = *p_;
    for (const auto& se : I.ses)
        if (se.reached > 0) throw std::runtime_error("engine: fit_vram before the first step");
    ck(cudaFree(I.smem), "free");
    I.smem = nullptr;
    size_t fr = 0, total = 0;
    ck(cudaMemGetInfo(&fr, &total), "memory");
    const uint64_t keep = keep_free + (2u << 20);  // and the allocation's last page
    I.budget = fr > keep ? fr - keep : 0;
    I.keep_free_mib = (int)(keep_free >> 20);
    I.vram_most = up_to;
    I.place(I.rings(I.caps, std::vector<char>(I.opt.slots, 1)));
}
void Engine::set_session_extra(uint64_t bytes) {
    p_->session_extra = bytes;
}
void Engine::layout(const int* cells, const bool* hot) {
    Impl& I = *p_;
    const int n = I.opt.slots;
    if (!I.resizable) throw std::runtime_error("engine: layout() needs a resizable engine");
    if (I.budget == 0) throw std::runtime_error("engine: fit_vram before layout()");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a layout");
    std::vector<int> c(cells, cells + n);
    std::vector<char> h(hot, hot + n);
    for (int sl = 0; sl < n; ++sl)
        if (c[sl] < 0 || c[sl] > I.opt.max_ctx || (c[sl] > 0 && I.ses[sl].position > c[sl]))
            throw std::runtime_error("engine: a session's size is 0 to max_ctx cells and holds what it read");
    const std::vector<int> ring = I.rings(c, h);  // before anything changes: it may find no room
    ck(cudaDeviceSynchronize(), "layout");
    // the pooled keys each kept session wrote, through host memory
    const size_t nl = I.qsa_layers();
    std::vector<std::vector<uint8_t>> pooled(n);
    for (int sl = 0; sl < n; ++sl) {
        const int pos = I.ses[sl].position;
        if (c[sl] == 0 || I.caps[sl] == 0 || pos == 0) continue;
        const size_t g = (size_t)(pos / IGROUP + 1) * ID;
        pooled[sl].resize(nl * g);
        size_t k = 0;
        for (size_t il = 0; il < I.L.size(); ++il)
            if (!I.L[il].recr)
                ck(cudaMemcpy(pooled[sl].data() + g * k++, I.qs[il].pooled[sl], g, cudaMemcpyDeviceToHost), "layout");
    }
    for (int sl = 0; sl < n; ++sl) {
        if (c[sl] == 0 && I.caps[sl] > 0) reset(sl);
        // the ring holds nothing past the position: a checkpoint further on would miss its cells
        for (auto it = I.ckpt.begin(); it != I.ckpt.end();)
            if (it->first.first == sl && it->second.position > I.ses[sl].position) {
                I.spare_ckpt.push_back(it->second.buf);
                it = I.ckpt.erase(it);
            } else {
                ++it;
            }
        I.ses[sl].reached = I.ses[sl].position;
    }
    ck(cudaFree(I.smem), "free");
    I.smem = nullptr;
    I.drop_graphs();
    for (int sl = 0; sl < n; ++sl)
        if (c[sl] == 0 && I.state_mem[sl] != nullptr) {
            ck(cudaFree(I.state_mem[sl]), "free");
            I.state_place(sl, nullptr);
        } else if (c[sl] > 0 && I.state_mem[sl] == nullptr) {
            I.state_place(sl, dalloc<float>(I.state_floats()));
        }
    I.caps = c;
    I.place(ring);
    for (int sl = 0; sl < n; ++sl) {
        const int pos = I.ses[sl].position;
        const size_t g = (size_t)(pos / IGROUP + 1) * ID;
        size_t k = 0;
        for (size_t il = 0; il < I.L.size() && !pooled[sl].empty(); ++il) {
            if (I.L[il].recr) continue;
            ck(cudaMemcpy(I.qs[il].pooled[sl], pooled[sl].data() + g * k++, g, cudaMemcpyHostToDevice), "layout");
            // the newest cells back into the ring from the host copy
            const KvCache& kv = I.qs[il].kv[sl];
            for (auto [d, hp] : {std::pair{kv.k, kv.hk}, std::pair{kv.v, kv.hv}})
                I.copy_cells(d, kv.ring, hp, 0, std::max(0, pos - (kv.ring - MAXT)), pos, I.st);
        }
        I.host_free(sl, c[sl]);
    }
}
std::vector<uint32_t> Engine::expert_hits() const {
    std::vector<uint32_t> h((size_t)p_->L.size() * kExperts);
    ck(cudaMemcpyAsync(h.data(), p_->hits, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, p_->st), "hits");
    ck(cudaStreamSynchronize(p_->st), "hits");
    return h;
}
int Engine::vram_cells(int slot) const {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    for (size_t il = 0; il < p_->L.size(); ++il)
        if (!p_->L[il].recr) return p_->qs[il].kv[slot].ring;
    return 0;
}
int Engine::session_ctx(int slot) const {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    return p_->cap(slot);
}
uint64_t Engine::cell_host_bytes() const {
    return (uint64_t)p_->qs.size() * 2 * AKV * qsa::KVROW;
}

Engine::~Engine() = default;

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
void Engine::warm() {
    Impl& I = *p_;
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before warm()");
    for (int mi = 0; mi < 2; ++mi)
        for (int a = 1; a <= I.slots; ++a)
            for (int T = a; T <= MAXT; ++T) I.build(mi, T, a);
    I.build_commit();
}
void Engine::prefetch_rows(int session, const int32_t* tokens, int n) {
    if (session < 0 || session >= p_->slots) throw std::runtime_error("engine: no such session");
    p_->ple_prefetch(session, tokens, n);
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
    Impl::Checkpoint& c = I.ckpt[{slot, id}];
    if (c.buf == nullptr && !I.spare_ckpt.empty()) {
        c.buf = I.spare_ckpt.back();
        I.spare_ckpt.pop_back();
    } else if (c.buf == nullptr) {
        ck(cudaMallocHost(&c.buf, I.ckpt_floats(slot) * sizeof(float)), "checkpoint");
    }
    I.copy_state(slot, c.buf, true);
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
    for (const auto& q : I.qs) stage_cache_clear(q, slot, I.st);
    Impl::Session& se = I.ses[slot];
    // a VRAM ring slot of a cell the session reads again may hold a later cell (any written up to `reached`, the
    // furthest ever): those cells come back from the host copy, in at most two runs of slots
    for (auto& q : I.qs) {
        const KvCache& kv = q.kv[slot];
        if (kv.hk == nullptr) continue;
        const int lo = std::max(0, c.position - (kv.ring - MAXT)), hi = std::min(c.position, se.reached - kv.ring);
        for (auto [d, h] : {std::pair{kv.k, kv.hk}, std::pair{kv.v, kv.hv}})
            I.copy_cells(d, kv.ring, h, 0, lo, hi, I.st);
    }
    se.position = c.position;
    se.history = c.history;
    ck(cudaStreamSynchronize(I.st), "restore");
}
void Engine::copy_session(int src, int id, int dst) {
    Impl& I = *p_;
    if (src < 0 || src >= I.slots || dst < 0 || dst >= I.slots || src == dst)
        throw std::runtime_error("engine: copy_session takes two sessions");
    const auto it = I.ckpt.find({src, id});
    if (it == I.ckpt.end()) throw std::runtime_error("engine: no such checkpoint");
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before a copy");
    const Impl::Checkpoint& c = it->second;
    const int P = c.position;
    if (P > I.cap(dst) || P > I.ses[src].reached)
        throw std::runtime_error("engine: the checkpoint is past the session's cells");
    reset(dst);
    ck(cudaStreamSynchronize(I.st), "copy");
    I.copy_state(dst, c.buf, false);
    I.host_need(dst, P);
    for (auto& q : I.qs) {
        const KvCache &from = q.kv[src], &to = q.kv[dst];
        if (from.k == nullptr) continue;
        if (q.pooled[src] != nullptr)
            ck(cudaMemcpyAsync(q.pooled[dst], q.pooled[src], (size_t)(P / IGROUP + 1) * ID, cudaMemcpyDeviceToDevice,
                               I.st),
               "copy");
        // every cell is in the host copy, or (without one) in the ring at its own slot
        for (int isv = 0; isv < 2; ++isv) {
            const uint8_t* s = isv ? (from.hv != nullptr ? from.hv : from.v) : (from.hk != nullptr ? from.hk : from.k);
            uint8_t* d = isv ? (to.hv != nullptr ? to.hv : to.v) : (to.hk != nullptr ? to.hk : to.k);
            I.copy_cells(d, 0, s, 0, 0, P, I.st);
            if (to.hk == nullptr) continue;
            // the newest cells into the ring from the host copy
            I.copy_cells(isv ? to.v : to.k, to.ring, d, 0, std::max(0, P - (to.ring - MAXT)), P, I.st);
        }
    }
    Impl::Session& se = I.ses[dst];
    se.position = se.reached = P;
    se.history = c.history;
    ck(cudaStreamSynchronize(I.st), "copy");
}
// A parked session's file: this header, its checkpoints' positions, the tokens to the furthest, each checkpoint's
// states, then per QSA layer the pooled keys and the K and V cells to the furthest
struct ParkHead {
    char magic[4];
    uint32_t version;
    uint64_t state_floats;
    uint32_t qsa_layers, kvrow;
    int32_t checkpoints, cells;
};
constexpr uint32_t kParkVersion = 1;
constexpr int kParkMax = 8;  // checkpoints a file
namespace {
struct File {
    FILE* f;
    File(const std::string& path, const char* mode) : f(std::fopen(path.c_str(), mode)) {
        if (f == nullptr) throw std::runtime_error("engine: cannot open " + path);
    }
    ~File() {
        if (f != nullptr) std::fclose(f);
    }
    void put(const void* p, size_t n) {
        if (n > 0 && std::fwrite(p, 1, n, f) != n) throw std::runtime_error("engine: a parked session's file: write");
    }
    void get(void* p, size_t n) {
        if (n > 0 && std::fread(p, 1, n, f) != n) throw std::runtime_error("engine: a parked session's file: short");
    }
    void skip(size_t n) {
        if (n > 0 && std::fseek(f, (long)n, SEEK_CUR) != 0)
            throw std::runtime_error("engine: a parked session's file: short");
    }
};
}  // namespace
void Engine::park(int slot, const std::vector<int>& ids, const std::string& path) {
    Impl& I = *p_;
    if (ids.empty() || (int)ids.size() > kParkMax) throw std::runtime_error("engine: 1 to 8 checkpoints a park");
    std::vector<const Impl::Checkpoint*> cs;
    for (int id : ids) {
        const auto it = I.ckpt.find({slot, id});
        if (it == I.ckpt.end()) throw std::runtime_error("engine: no such checkpoint");
        cs.push_back(&it->second);
    }
    const Impl::Checkpoint* top =
        *std::max_element(cs.begin(), cs.end(), [](const auto* a, const auto* b) { return a->position < b->position; });
    const int P = top->position;
    if (P > I.ses[slot].reached) throw std::runtime_error("engine: the session went back before a checkpoint");
    ck(cudaStreamSynchronize(I.st), "park");
    const size_t rb = (size_t)AKV * qsa::KVROW, nf = I.ckpt_floats(slot);
    ParkHead h{{'Q', '4', 'P', 'K'}, kParkVersion,       nf, (uint32_t)I.qsa_layers(),
               (uint32_t)qsa::KVROW, (int32_t)cs.size(), P};
    File f(path, "wb");
    f.put(&h, sizeof h);
    for (const auto* c : cs) f.put(&c->position, sizeof c->position);
    f.put(top->history.data(), (size_t)P * sizeof(int32_t));
    for (const auto* c : cs) f.put(c->buf, nf * sizeof(float));
    std::vector<uint8_t> tmp;
    auto from_device = [&](const uint8_t* d, size_t n) {
        tmp.resize(n);
        ck(cudaMemcpy(tmp.data(), d, n, cudaMemcpyDeviceToHost), "park");
        f.put(tmp.data(), n);
    };
    for (size_t il = 0; il < I.L.size(); ++il) {
        if (I.L[il].recr) continue;
        const QsaSessions& q = I.qs[il];
        const KvCache& kv = q.kv[slot];
        if (kv.k == nullptr || q.pooled[slot] == nullptr) throw std::runtime_error("engine: the session is closed");
        from_device(q.pooled[slot], (size_t)(P / IGROUP + 1) * ID);
        // every cell is in the host copy, or (without one) in the ring at its own slot
        for (int isv = 0; isv < 2; ++isv) {
            if (kv.hk != nullptr)
                f.put(isv ? kv.hv : kv.hk, (size_t)P * rb);
            else
                from_device(isv ? kv.v : kv.k, (size_t)P * rb);
        }
    }
}
int Engine::checkpoint_position(int slot, int id) const {
    const auto it = p_->ckpt.find({slot, id});
    return it == p_->ckpt.end() ? -1 : it->second.position;
}
std::vector<int32_t> Engine::unpark(int slot, const std::vector<int>& ids, const std::string& path, int upto) {
    Impl& I = *p_;
    if (I.mode == Recur::Verify) throw std::runtime_error("engine: accept() before an unpark");
    File f(path, "rb");
    ParkHead h{};
    f.get(&h, sizeof h);
    const size_t rb = (size_t)AKV * qsa::KVROW, nf = I.ckpt_floats(slot);
    if (std::memcmp(h.magic, "Q4PK", 4) != 0 || h.version != kParkVersion || h.state_floats != nf ||
        h.qsa_layers != I.qsa_layers() || h.kvrow != (uint32_t)qsa::KVROW || h.checkpoints < 1 ||
        h.checkpoints > kParkMax || h.cells < 0)
        throw std::runtime_error("engine: " + path + " is not a session parked by this model");
    if (!ids.empty() && (int)ids.size() != h.checkpoints)
        throw std::runtime_error("engine: " + path + " holds " + std::to_string(h.checkpoints) + " checkpoints");
    for (const auto& q : I.qs) stage_cache_clear(q, slot, I.st);
    int pos[kParkMax];
    f.get(pos, (size_t)h.checkpoints * sizeof(int));
    // the furthest checkpoint to `upto`
    int k = -1;
    for (int i = 0; i < h.checkpoints; ++i)
        if (pos[i] <= std::min(upto, h.cells) && (k < 0 || pos[i] > pos[k])) k = i;
    if (k < 0) throw std::runtime_error("engine: no checkpoint of " + path + " to that position");
    const int P = pos[k], C = h.cells;
    if (P > I.cap(slot)) throw std::runtime_error("engine: a parked session past the session's cells");
    reset(slot);
    ck(cudaStreamSynchronize(I.st), "unpark");
    std::vector<int32_t> tokens(P);
    f.get(tokens.data(), (size_t)P * sizeof(int32_t));
    f.skip((size_t)(C - P) * sizeof(int32_t));
    std::vector<float> st(nf);
    for (int i = 0; i < h.checkpoints; ++i) {
        const bool keep = !ids.empty() && ids[i] >= 0 && pos[i] <= P;
        if (i != k && !keep) {
            f.skip(nf * sizeof(float));
            continue;
        }
        f.get(st.data(), nf * sizeof(float));
        if (i == k) {
            I.copy_state(slot, st.data(), false);
            ck(cudaStreamSynchronize(I.st), "unpark");
        }
        if (keep) {  // one of the session's checkpoints again (its cells are the session's to P)
            Impl::Checkpoint& c = I.ckpt[{slot, ids[i]}];
            if (c.buf == nullptr && !I.spare_ckpt.empty()) {
                c.buf = I.spare_ckpt.back();
                I.spare_ckpt.pop_back();
            } else if (c.buf == nullptr) {
                ck(cudaMallocHost(&c.buf, nf * sizeof(float)), "checkpoint");
            }
            std::memcpy(c.buf, st.data(), nf * sizeof(float));
            c.position = pos[i];
            c.history.assign(tokens.begin(), tokens.begin() + pos[i]);
        }
    }
    I.host_need(slot, P);
    std::vector<uint8_t> tmp;
    for (size_t il = 0; il < I.L.size(); ++il) {
        if (I.L[il].recr) continue;
        const QsaSessions& q = I.qs[il];
        const KvCache& kv = q.kv[slot];
        if (kv.k == nullptr || q.pooled[slot] == nullptr) throw std::runtime_error("engine: the session is closed");
        tmp.resize((size_t)(C / IGROUP + 1) * ID);
        f.get(tmp.data(), tmp.size());
        ck(cudaMemcpy(q.pooled[slot], tmp.data(), (size_t)(P / IGROUP + 1) * ID, cudaMemcpyHostToDevice), "unpark");
        for (int isv = 0; isv < 2; ++isv) {
            uint8_t* ring = isv ? kv.v : kv.k;
            if (kv.hk == nullptr) {
                tmp.resize((size_t)P * rb);
                f.get(tmp.data(), tmp.size());
                ck(cudaMemcpy(ring, tmp.data(), tmp.size(), cudaMemcpyHostToDevice), "unpark");
            } else {
                uint8_t* host = isv ? kv.hv : kv.hk;
                f.get(host, (size_t)P * rb);
                // the newest cells into the ring from the host copy
                I.copy_cells(ring, kv.ring, host, 0, std::max(0, P - (kv.ring - MAXT)), P, I.st);
            }
            f.skip((size_t)(C - P) * rb);
        }
    }
    Impl::Session& se = I.ses[slot];
    se.position = se.reached = P;
    se.history = tokens;
    ck(cudaStreamSynchronize(I.st), "unpark");
    return tokens;
}
void Engine::argmax(int32_t* out) {
    Impl& I = *p_;
    op_argmax(I.logits, I.V, I.window_T, I.amscr, I.amax, I.st);
    ck(cudaMemcpyAsync(I.h_amax, I.amax, I.window_T * sizeof(int32_t), cudaMemcpyDeviceToHost, I.st), "argmax");
    ck(cudaStreamSynchronize(I.st), "argmax");
    std::memcpy(out, I.h_amax, I.window_T * sizeof(int32_t));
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
cudaStream_t Engine::stream() const {
    return p_->st;
}
DeviceTable Engine::token_embedding() const {
    return DeviceTable{p_->embd.d, p_->embd.type, p_->embd_rb};
}
double Engine::ple_host_ms() const {
    return p_->ple_ms;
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
    if (I.state_mem[slot] != nullptr) {  // a closed session has no states
        for (auto [p, n] : I.state_of(slot)) ck(cudaMemsetAsync(p, 0, n * sizeof(float), I.st), "reset");
        ck(cudaStreamSynchronize(I.st), "reset");
    }
    for (auto it = I.ckpt.begin(); it != I.ckpt.end();)
        if (it->first.first == slot) {
            I.spare_ckpt.push_back(it->second.buf);
            it = I.ckpt.erase(it);
        } else {
            ++it;
        }
    for (const auto& q : I.qs) stage_cache_clear(q, slot, I.st);
    ck(cudaStreamSynchronize(I.st), "reset");
    I.ses[slot] = Impl::Session{};
    I.mode = Recur::Step;
}

}  // namespace q4
