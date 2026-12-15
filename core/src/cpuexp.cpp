#include "cpuexp.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace q4 {
namespace {

// tiled IQ4_NL (mmv.cu): per (8 rows, super-block of 256) 1024 B of codes in B-fragment order, lane (n, c) owning 32
// B (block ib's word ib holds the codes of k = 4c..4c+3 in its low half, 4c+16..4c+19 in its high half, a nibble
// each), then the 8 rows' fp16 block scales, 16 B a row
constexpr int kTile = 1152, kCodes = 1024, kTileGroup = 16;  // tiles a work item

#define Q4_CPU __attribute__((target("avx2,fma,f16c,avxvnni")))

// r[i] = column i of the 8x8 matrix of rows r
Q4_CPU inline void transpose8(__m256 (&r)[8]) {
    const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20), r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20), r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    r[4] = _mm256_permute2f128_ps(u0, u4, 0x31), r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[6] = _mm256_permute2f128_ps(u2, u6, 0x31), r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

// one token's activations for the dots: per super-block, per (c, half h) of a lane's codes, the 8 blocks' 4 bytes of
// qx (then qr) at those k, plus 128 (the dots' unsigned operand)
struct Act {
    uint32_t x[8][8][8], r[8][8][8];  // [super-block][2c + h][block]
    float dx[64], dr[64];             // [block]
};

// token t's Act from QAct fragments frag[plane][kb][lane][4 words] and scales scale[kb][row][4]
void act_of(const uint32_t* frag, const float* scale, int nkb, int t, Act& a) {
    const int p = t / 8, g = t % 8;
    for (int kb = 0; kb < nkb; ++kb) {
        for (int c = 0; c < 4; ++c) {
            const uint32_t* w = frag + (((size_t)p * nkb + kb) * 32 + g * 4 + c) * 4;
            for (int h = 0; h < 2; ++h) {
                a.x[kb / 8][2 * c + h][kb % 8] = w[h] ^ 0x80808080u;
                a.r[kb / 8][2 * c + h][kb % 8] = w[2 + h] ^ 0x80808080u;
            }
        }
        const float* s = scale + ((size_t)kb * 8 + g) * 4 + (p ? 2 : 0);
        a.dx[kb] = s[0], a.dr[kb] = s[1];
    }
}

// tiles [t0, t1) of the matrix at w for tokens tok[0..n) (acts a), into y[token][rows]: the int8 kernel's sums
Q4_CPU void tiles(const uint8_t* w, int rows, int K, int ks, int t0, int t1, const int* tok, int n, const Act* const* a,
                  float* y) {
    const int nsb = K / 256;
    const __m256i mask = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12,
                                          13, 2, 3, 6, 7, 10, 11, 14, 15);
    const __m256i lut = _mm256_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113, -127,
                                         -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m256i low = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi8(1);
    for (int tl = t0; tl < t1; ++tl) {
        __m256 acc[4][16];
        for (int s = 0; s < ks; ++s)
            for (int j = 0; j < n; ++j) acc[s][j] = _mm256_setzero_ps();
        for (int s = 0; s < ks; ++s)
            for (int sb = nsb * s / ks; sb < nsb * (s + 1) / ks; ++sb) {
                const uint8_t* t = w + ((size_t)tl * nsb + sb) * kTile;
                __m256i code[8][8], csum[8];
                for (int r = 0; r < 8; ++r) {
                    csum[r] = _mm256_setzero_si256();
                    for (int c = 0; c < 4; ++c) {
                        const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 32 * (4 * r + c)));
                        const __m256i sh = _mm256_shuffle_epi8(l, mask);
                        const __m256i lo = _mm256_and_si256(sh, low),
                                      hi = _mm256_and_si256(_mm256_srli_epi16(sh, 4), low);
                        code[r][2 * c] = _mm256_shuffle_epi8(lut, _mm256_unpacklo_epi8(lo, hi));
                        code[r][2 * c + 1] = _mm256_shuffle_epi8(lut, _mm256_unpackhi_epi8(lo, hi));
                        csum[r] = _mm256_dpbusd_avx_epi32(csum[r], ones, code[r][2 * c]);
                        csum[r] = _mm256_dpbusd_avx_epi32(csum[r], ones, code[r][2 * c + 1]);
                    }
                    csum[r] = _mm256_slli_epi32(csum[r], 7);
                }
                __m256 sw[8];
                for (int r = 0; r < 8; ++r)
                    sw[r] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t + kCodes + 16 * r)));
                transpose8(sw);
                for (int j = 0; j < n; ++j) {
                    __m256 vi[8], vr[8];
                    for (int r = 0; r < 8; ++r) {
                        __m256i ax = _mm256_setzero_si256(), ar = _mm256_setzero_si256();
                        for (int g = 0; g < 8; ++g) {
                            ax = _mm256_dpbusd_avx_epi32(
                                ax, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j]->x[sb][g])), code[r][g]);
                            ar = _mm256_dpbusd_avx_epi32(
                                ar, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j]->r[sb][g])), code[r][g]);
                        }
                        vi[r] = _mm256_cvtepi32_ps(_mm256_sub_epi32(ax, csum[r]));
                        vr[r] = _mm256_cvtepi32_ps(_mm256_sub_epi32(ar, csum[r]));
                    }
                    transpose8(vi);
                    transpose8(vr);
                    for (int ib = 0; ib < 8; ++ib) {
                        const int kb = sb * 8 + ib;
                        const __m256 in = _mm256_fmadd_ps(vi[ib], _mm256_set1_ps(a[j]->dx[kb]),
                                                          _mm256_mul_ps(vr[ib], _mm256_set1_ps(a[j]->dr[kb])));
                        acc[s][j] = _mm256_fmadd_ps(sw[ib], in, acc[s][j]);
                    }
                }
            }
        for (int j = 0; j < n; ++j) {
            __m256 v = acc[0][j];
            for (int s = 1; s < ks; ++s) v = _mm256_add_ps(v, acc[s][j]);
            _mm256_storeu_ps(y + (size_t)tok[j] * rows + (size_t)tl * 8, v);
        }
    }
}

struct Item {
    int slot, t0, t1;
};

}  // namespace

struct CpuExperts {
    std::vector<std::thread> th;
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> quit{false};
    std::mutex m;
    std::condition_variable cv;
    int sleeping = 0;  // under m
    // the pass: its shape, items and per slot its routed tokens; the activations shared by every slot (or none).
    // next packs the pass's number, its item count and the next item: a worker claims an item by compare-and-swap,
    // so one still leaving a pass can take nothing from the next
    static constexpr int kItems = CpuIo::kSlots * 256 / kTileGroup;
    const CpuPass* p = nullptr;
    CpuIo* io = nullptr;
    Item items[kItems];
    int tok[CpuIo::kSlots][16], ntok[CpuIo::kSlots];
    Act shared[16];
    std::atomic<uint64_t> next{0};
    std::atomic<int> done{0};
    // cpu_experts_watch
    std::thread watcher;
    CpuPass wp[2];
    CpuIo* wio[2] = {};
    int nw = 0;
    static uint64_t pack(uint64_t pass, uint64_t count, uint64_t i) { return pass << 40 | count << 20 | i; }

    void item(const Item& it) {
        const CpuPass& q = *p;
        const int k = it.slot, n = ntok[k], nkb = q.K / 32;
        const Act* a[16];
        thread_local Act own[16];
        if (q.per_slot) {
            const size_t fw = (size_t)2 * nkb * 32 * 4, sw = (size_t)nkb * 8 * 4;
            for (int j = 0; j < n; ++j) act_of(io->frag + k * fw, io->scale + k * sw, nkb, tok[k][j], own[j]);
        }
        for (int j = 0; j < n; ++j) a[j] = q.per_slot ? &own[j] : &shared[tok[k][j]];
        tiles(io->at[k], q.rows, q.K, q.ks, it.t0, it.t1, tok[k], n, a, io->y + (size_t)k * 16 * q.rows);
    }
    void work(uint64_t pass) {
        uint64_t v = next.load(std::memory_order_acquire);
        for (;;) {
            const uint64_t i = v & 0xFFFFF, count = v >> 20 & 0xFFFFF;
            if (v >> 40 != (pass & 0xFFFFFF) || i >= count) return;
            if (!next.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) continue;
            item(items[i]);
            done.fetch_add(1, std::memory_order_release);
            v = next.load(std::memory_order_acquire);
        }
    }
    // runs a watched pass when its seq moves; spins while passes come (a decode step brings 80), naps after 5 ms idle
    void watch() {
        uint32_t last[2] = {};
        auto idle = std::chrono::steady_clock::now();
        while (!quit.load()) {
            bool ran = false;
            for (int i = 0; i < nw; ++i) {
                const uint32_t s = __atomic_load_n(&wio[i]->seq, __ATOMIC_ACQUIRE);
                if (s == last[i]) continue;
                last[i] = s;
                cpu_experts_run(this, wp[i], wio[i]);
                __atomic_store_n(&wio[i]->done, s, __ATOMIC_RELEASE);
                ran = true;
            }
            if (ran)
                idle = std::chrono::steady_clock::now();
            else if (std::chrono::steady_clock::now() - idle > std::chrono::milliseconds(5))
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            else
                _mm_pause();
        }
    }
    void worker() {
        uint64_t seen = gen.load(std::memory_order_acquire);
        for (;;) {
            // spin a while for the next pass (a decode step brings one every few hundred microseconds), then sleep
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; gen.load(std::memory_order_acquire) == seen && !quit.load(); ++i) {
                _mm_pause();
                if ((i & 255) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(3)) {
                    std::unique_lock<std::mutex> l(m);
                    ++sleeping;
                    cv.wait(l, [&] { return gen.load() != seen || quit.load(); });
                    --sleeping;
                    t0 = std::chrono::steady_clock::now();
                }
            }
            if (quit.load()) return;
            seen = gen.load(std::memory_order_acquire);
            work(seen);
        }
    }
};

CpuExperts* cpu_experts_open(int threads) {
    if (threads < 1) return nullptr;
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c") ||
        !__builtin_cpu_supports("avxvnni"))
        return nullptr;
    CpuExperts* c = new CpuExperts;
    for (int i = 0; i < threads; ++i) c->th.emplace_back([c] { c->worker(); });
    return c;
}

void cpu_experts_close(CpuExperts* c) {
    if (c == nullptr) return;
    {
        std::lock_guard<std::mutex> l(c->m);
        c->quit = true;
    }
    c->cv.notify_all();
    for (auto& t : c->th) t.join();
    if (c->watcher.joinable()) c->watcher.join();
    delete c;
}

void cpu_experts_run(CpuExperts* c, const CpuPass& p, CpuIo* io) {
    c->p = &p;
    c->io = io;
    int ni = 0;
    const int T = io->T, nkb = p.K / 32;
    bool any[16] = {};
    for (int k = 0; k < io->count; ++k) {
        c->ntok[k] = 0;
        if (!io->host[k]) continue;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < 8; ++j)
                if (io->slot_of[t * 8 + j] == k) c->tok[k][c->ntok[k]++] = t, any[t] = true;
        for (int t0 = 0; t0 < p.rows / 8; t0 += kTileGroup)
            c->items[ni++] = {k, t0, std::min(t0 + kTileGroup, p.rows / 8)};
    }
    if (ni == 0) return;
    if (!p.per_slot)
        for (int t = 0; t < T; ++t)
            if (any[t]) act_of(io->frag, io->scale, nkb, t, c->shared[t]);
    const uint64_t pass = c->gen.load(std::memory_order_relaxed) + 1;
    c->done.store(0, std::memory_order_relaxed);
    c->next.store(CpuExperts::pack(pass & 0xFFFFFF, ni, 0), std::memory_order_release);
    c->gen.store(pass, std::memory_order_release);
    {
        std::lock_guard<std::mutex> l(c->m);
        if (c->sleeping > 0) c->cv.notify_all();
    }
    c->work(pass);
    while (c->done.load(std::memory_order_acquire) < ni) _mm_pause();
}

void cpu_experts_watch(CpuExperts* c, const CpuPass* p, CpuIo* const* io, int n) {
    for (int i = 0; i < n; ++i) {
        c->wp[i] = p[i], c->wio[i] = io[i];
        io[i]->seq = io[i]->done = 0;
    }
    c->nw = n;
    c->watcher = std::thread([c] { c->watch(); });
}

}  // namespace q4
