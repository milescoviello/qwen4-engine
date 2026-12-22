#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "m5/c12.cuh"
#include "m5/cpuexp.hpp"
#include "m5/gemm.cuh"
#include "m5/geo.hpp"
#include "m5/kern.cuh"
#include "m5/st.hpp"
#include "m5/store.hpp"
#include "m5/vision.hpp"
#include "m5check.cuh"

using namespace m5;
using namespace m5::geo;

namespace m5check {

std::vector<uint8_t> ram_copy(std::vector<uint8_t> x) {
    group_down_host(x.data() + DOWN);
    return x;
}

static void test_expert_ram(const std::vector<uint8_t>& grouped, const float* dx, const std::vector<double>& href,
                            const std::vector<double>& yref, const std::string& pre) {
    uint8_t* hs;
    const uint8_t** slots;
    cudaMallocHost(&hs, grouped.size());
    cudaMallocHost(&slots, K * sizeof(void*));
    std::memcpy(hs, grouped.data(), grouped.size());
    for (int p = 0; p < K; ++p) slots[p] = p % 3 == 1 ? hs : nullptr;
    const float mark = 7.f;
    std::vector<float> y0(size_t(K) * LAT, mark), y(size_t(K) * LAT), h(size_t(K) * FE);
    std::vector<int> cpu0(K, 5), cpu(K);
    float *dh, *dy = dev(y0);
    int* dc = dev(cpu0);
    cudaMalloc(&dh, size_t(K) * FE * 4);
    RamList* list = nullptr;
    cudaMalloc(&list, sizeof(RamList));
    for (int misses : {0, 1}) {
        int* dn = dev(std::vector<int>{misses});
        experts_ram(slots, dn, dx, LAT, dh, dy, dc, list, K, nullptr);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(cpu.data(), dc, K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dn);
        std::vector<double> hg, yg;
        std::vector<float> hs_, ys_;
        int wrong = 0;
        for (int p = 0; p < K; ++p) {
            const bool gpu = misses && p % 3 == 1;
            wrong += cpu[p] != (gpu ? -1 : 5);
            for (int r = 0; r < LAT; ++r)
                if (gpu)
                    yg.push_back(yref[size_t(p) * LAT + r]), ys_.push_back(y[size_t(p) * LAT + r]);
                else
                    wrong += y[size_t(p) * LAT + r] != mark;
            for (int r = 0; gpu && r < FE; ++r)
                hg.push_back(href[size_t(p) * FE + r]), hs_.push_back(h[size_t(p) * FE + r]);
        }
        const std::string what = "expert " + pre + (misses ? " from RAM" : " from RAM, no misses");
        report((what + ": rows and CPU marks not its own (count)").c_str(), wrong, 0);
        if (misses) {
            report((what + " up").c_str(), rel(hg, hs_), 1e-5);
            report((what + " down").c_str(), rel(yg, ys_), 1e-5);
        }
    }
    cudaFreeHost(hs), cudaFreeHost(slots), cudaFree(dh), cudaFree(dy), cudaFree(dc), cudaFree(list);
}

void test_expert(const Checkpoint& c, int layer, int e) {
    static const float lut[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    std::string pre = "layers." + std::to_string(layer) + ".experts." + std::to_string(e);
    const Tensor* t[4] = {&c.get(pre + ".w1.weight", DType::U8, {FE, LAT / 2}),
                          &c.get(pre + ".w1.weight_scale", DType::U8, {FE, LAT / 32}),
                          &c.get(pre + ".w2.weight", DType::U8, {LAT, FE / 2}),
                          &c.get(pre + ".w2.weight_scale", DType::U8, {LAT, FE / 32})};
    std::vector<uint8_t> slot;
    for (auto* x : t) slot.insert(slot.end(), x->data, x->data + x->bytes);
    auto deq = [&](const uint8_t* codes, const uint8_t* sc, int cols, int r, int k) {
        uint8_t b = codes[size_t(r) * cols / 2 + k / 2];
        float v = lut[k & 1 ? b >> 4 : b & 15];
        uint8_t ex = sc[size_t(r) * cols / 32 + k / 32];
        return v * (ex ? std::ldexp(1.f, int(ex) - 127) : std::ldexp(1.f, -127));
    };
    std::vector<float> x(size_t(K) * LAT);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.11 * i + 0.5);
    auto expert_ref = [&](const std::vector<float>& xin, std::vector<double>& href, std::vector<double>& yref) {
        href.assign(size_t(K) * FE, 0), yref.assign(size_t(K) * LAT, 0);
        for (int p = 0; p < K; ++p) {
            for (int r = 0; r < FE; ++r) {
                double a = 0;
                for (int k = 0; k < LAT; ++k)
                    a += deq(t[0]->data, t[1]->data, LAT, r, k) * xin[size_t(p / K) * LAT + k];
                double v = CLAMP * std::tanh(a / CLAMP);
                href[size_t(p) * FE + r] = v > 0 ? v * v : 0;
            }
            for (int r = 0; r < LAT; ++r) {
                double a = 0;
                for (int k = 0; k < FE; ++k) a += deq(t[2]->data, t[3]->data, FE, r, k) * href[size_t(p) * FE + k];
                yref[size_t(p) * LAT + r] = a;
            }
        }
    };
    std::vector<double> href, yref;
    expert_ref(x, href, yref);
    const std::vector<float> x0(x);  // before the negative control's change
    const std::vector<uint8_t> grouped = ram_copy(slot);
    uint8_t* ds = dev(grouped);
    std::vector<const uint8_t*> ptrs(K, ds);
    const uint8_t** dp = dev(ptrs);
    if (perturb) x[0] += 1.f;
    float* dx = dev(x);
    float *dh, *dy;
    cudaMalloc(&dh, size_t(K) * FE * 4);
    cudaMalloc(&dy, size_t(K) * LAT * 4);
    expert_up(dp, dx, LAT, dh, K, nullptr);
    expert_down(dp, dh, dy, K, nullptr);
    std::vector<float> h(size_t(K) * FE), y(size_t(K) * LAT);
    cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    report(("expert " + pre + " up").c_str(), rel(href, h), 1e-5);
    report(("expert " + pre + " down").c_str(), rel(yref, y), 1e-5);
    test_expert_ram(grouped, dx, href, yref, pre);
    uint64_t zeros = 0;
    for (double v : href) zeros += v == 0;
    std::printf("expert %s: %.1f%% of the hidden values are zero\n", pre.c_str(), 100.0 * zeros / href.size());
    std::vector<float> yc(size_t(K) * LAT);
    std::vector<CpuJob> jobs;
    for (int p = 0; p < K; ++p) {
        if (jobs.empty() || jobs.back().n == CpuJob::MAX)
            jobs.push_back({{grouped.data(), grouped.data() + W1B, grouped.data() + DOWN}, 0, {}, {}});
        CpuJob& j = jobs.back();
        j.lat[j.n] = x.data() + size_t(p / K) * LAT;
        j.y[j.n++] = yc.data() + size_t(p) * LAT;
    }
    CpuExperts(8).run(jobs);
    // the CPU's up projection takes the latents as int8 per 32 values (max / 127): against the reference on those
    std::vector<float> xq(x0);
    for (size_t b = 0; b < xq.size(); b += 32) {
        float m = 0;
        for (size_t i = b; i < b + 32; ++i) m = std::max(m, std::fabs(xq[i]));
        for (size_t i = b; i < b + 32; ++i) xq[i] = m > 0 ? std::lrintf(xq[i] * (127.f / m)) * (m / 127.f) : 0.f;
    }
    std::vector<double> hq, yq;
    expert_ref(xq, hq, yq);
    report(("cpu expert " + pre + " (int8 latents)").c_str(), rel(yq, yc), 1e-5);
    std::printf("cpu expert %s: int8 latents vs fp32 rel err %.2e\n", pre.c_str(), rel(yref, yc));
    cudaFree(ds), cudaFree(dp), cudaFree(dx), cudaFree(dh), cudaFree(dy);
}

static std::vector<std::vector<uint8_t>> store_layer(const Checkpoint& c, int layer, int step,
                                                     std::vector<std::array<Part, 4>>& src) {
    std::vector<std::vector<uint8_t>> want;
    for (int e = 0; e < NE; ++e) {
        std::string pre = "layers." + std::to_string(layer) + ".experts." + std::to_string(e);
        const Tensor* t[4] = {&c.get(pre + ".w1.weight", DType::U8, {FE, LAT / 2}),
                              &c.get(pre + ".w1.weight_scale", DType::U8, {FE, LAT / 32}),
                              &c.get(pre + ".w2.weight", DType::U8, {LAT, FE / 2}),
                              &c.get(pre + ".w2.weight_scale", DType::U8, {LAT, FE / 32})};
        src.push_back({Part{t[0]->dfd, t[0]->off, t[0]->bytes}, Part{t[1]->dfd, t[1]->off, t[1]->bytes},
                       Part{t[2]->dfd, t[2]->off, t[2]->bytes}, Part{t[3]->dfd, t[3]->off, t[3]->bytes}});
        if (e % step) continue;
        want.emplace_back();
        for (auto* x : t) want.back().insert(want.back().end(), x->data, x->data + x->bytes);
    }
    return want;
}

// regression: uploads waited for a read that never came and the store hung
void test_store(const Checkpoint& c) {
    const int R = 16, STEP = 32;
    std::vector<std::array<Part, 4>> src;
    auto a = store_layer(c, 5, STEP, src), b = store_layer(c, 41, STEP, src);
    if (perturb) a[3][SLOT / 2] ^= 1;
    uint8_t* pool;
    cudaMalloc(&pool, uint64_t(R) * SLOT);
    cudaStream_t s;
    cudaStreamCreate(&s);
    std::vector<uint32_t> uses(2 * NE, 0);
    auto in_vram = [&](Store& st, int key, const std::vector<uint8_t>& want) {
        const uint8_t* d = st.vram(key);
        if (!d) throw std::runtime_error("expert store: a promoted expert is not in VRAM");
        std::vector<uint8_t> got(SLOT);
        cudaMemcpy(got.data(), d, SLOT, cudaMemcpyDeviceToHost);
        return got != want;
    };
    auto settle = [&](Store& st) {
        auto done = std::async(std::launch::async, [&] {
            st.wait(s);
            cudaStreamSynchronize(s);
        });
        if (done.wait_for(std::chrono::seconds(30)) == std::future_status::timeout) {
            std::printf("store: uploads still not done after 30 s FAIL\n");
            std::fflush(stdout);
            std::_Exit(1);
        }
        done.get();
    };
    uint64_t ram_differ = 0, vram_differ = 0, back_differ = 0;
    {
        Store st(2 * NE, std::move(src), pool, R, 0, uint64_t(NE) * (SLOT + 4 * 4096), 4096, 8, uses.data());
        st.begin_step();
        for (int i = 0; i < R; ++i) st.prefetch_ram(i * STEP);
        for (int i = 0; i < R; ++i) ram_differ += std::memcmp(st.ram(i * STEP), ram_copy(a[i]).data(), SLOT) != 0;
        for (int i = 0; i < R; ++i) st.promote(i * STEP);
        settle(st);
        for (int i = 0; i < R; ++i) vram_differ += in_vram(st, i * STEP, ram_copy(a[i]));
        st.begin_step();
        st.prefetch_layer(NE, 2 * NE);
        for (int e = 0; e < NE; e += STEP)
            ram_differ += std::memcmp(st.ram(NE + e), ram_copy(b[e / STEP]).data(), SLOT) != 0;
        for (int e = 0; e < NE; ++e) st.ram(NE + e);
        st.begin_step();
        for (int i = 0; i < R; ++i) {
            for (int h = 0; h < 3; ++h) st.hit(NE + i * STEP);
            st.promote(NE + i * STEP);
        }
        st.begin_step();
        for (int i = 0; i < R; ++i) {
            for (int h = 0; h < 5; ++h) st.hit(i * STEP);
            st.promote(i * STEP);
        }
        settle(st);
        for (int i = 0; i < R; ++i) back_differ += in_vram(st, i * STEP, ram_copy(a[i]));
        std::printf("store: %llu experts copied down from VRAM\n", (unsigned long long)st.stats().demotions);
        if (st.stats().demotions == 0) ++fails;
    }
    report_exact("store RAM copies", ram_differ);
    report_exact("store VRAM copies", vram_differ);
    report_exact("store VRAM copies wanted back", back_differ);
    cudaStreamDestroy(s);
    cudaFree(pool);
}
void test_cold_by_prompt_pos(const Checkpoint& c) {
    std::vector<std::array<Part, 4>> src;
    store_layer(c, 5, NE, src);
    store_layer(c, 41, NE, src);
    uint8_t* pool;
    cudaMalloc(&pool, SLOT);
    std::vector<uint32_t> uses(2 * NE, 0);
    const int64_t pos[5] = {100, 10, 50, 5, 200};
    auto settle = [] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
    uint64_t grew = 0, at_cap = 0, decoding = 0;
    {
        Store st(2 * NE, std::move(src), pool, 1, 0, uint64_t(NE) * (SLOT + 4 * 4096), 4096, 8, uses.data());
        st.set_cold_cap(4);
        st.begin_step();
        for (int k = 0; k < NE; ++k) st.ram(k);
        settle();
        {
            const PromptReads reading(st);
            for (int i = 0; i < 4; ++i) st.begin_step(), st.prompt_pos(NE + i, pos[i]), st.ram(NE + i);
            settle();
            for (int i = 0; i < 4; ++i) grew += !st.in_ram(NE + i);
            st.begin_step();
            st.prompt_pos(NE + 4, pos[4]);
            st.ram(NE + 4);
            settle();
            const int gone = perturb ? 0 : 3;
            for (int i = 0; i < 5; ++i) at_cap += st.in_ram(NE + i) == (i == gone);
        }
        st.begin_step();
        st.ram(NE + 5);
        settle();
        for (int i : {0, 1, 2, 4, 5}) decoding += st.in_ram(NE + i) == (i == 1);
    }
    report_exact("store: under the cap a prompt's read takes a warm slot, its cold reads stay", grew);
    report_exact("store: at the cap the cold slot a prompt routed least recently goes", at_cap);
    report_exact("store: a decoding read takes the cold slot a prompt routed least recently", decoding);
    cudaFree(pool);
}
void test_free_ram_first(const Checkpoint& c) {
    std::vector<std::array<Part, 4>> src;
    store_layer(c, 5, NE, src);
    uint8_t* pool;
    cudaMalloc(&pool, SLOT);
    std::vector<uint32_t> uses(NE, 0);
    uint64_t lost = 0;
    {
        Store st(NE, std::move(src), pool, 1, 0, uint64_t(NE) * (SLOT + 4 * 4096), 4096, 8, uses.data());
        {
            const PromptReads reading(st);
            for (int i = 0; i < 4; ++i) st.begin_step(), st.prompt_pos(i, 10 + i), st.ram(i);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        st.begin_step();
        st.ram(4);
        st.ram(5);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        for (int i = 0; i < 4; ++i) lost += !st.in_ram(i);
    }
    report_exact("store: decoding takes a free RAM slot before a prompt's cold one", lost != (perturb ? 1u : 0u));
    cudaFree(pool);
}
void test_huge_blocks() {
    std::istringstream info(
        "Node 0, zone      DMA      1      0      0      0      0      0      0      0      1      1      2\n"
        "Node 0, zone   Normal  68841  34902  15224   7293   2767    483    918    752     52      3      5\n");
    const int64_t dma = 1 + 2 * 2, normal = 3 + 5 * 2;
    const int64_t want = dma + normal + (perturb ? 1 : 0);
    report_exact("free 2 MiB blocks from buddyinfo", uint64_t(std::llabs(huge_blocks(info, 4096) - want)));
}
}  // namespace m5check
