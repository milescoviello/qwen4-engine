// q4ple MODEL [N]: N random rows of the PLE table read at once by RowReader, against the same bytes from the mapping,
// and the time a gather of 64 rows takes (rows mostly not in the page cache, the same rows again, and new rows
// prefetched 1 ms before).
// Q4_PERTURB=1 reads each row one past the asked one (the negative control: must fail).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "gguf.hpp"
#include "rows.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: q4ple MODEL [N]\n");
        return 2;
    }
    q4::GgufFile f(argv[1]);
    const q4::TensorInfo& t = f.need("per_layer_token_embd.weight");
    const q4::BlockGeom g = q4::block_geom(t.type);
    const uint64_t rb = (uint64_t)(t.shape[0] / g.elems * g.bytes), nrows = (uint64_t)t.shape[1];
    q4::RowReader rd(f.path(t), f.file_offset(t), (uint32_t)rb);
    const int n = argc > 2 ? std::atoi(argv[2]) : 4096;
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    std::mt19937_64 rng(std::random_device{}());
    std::vector<uint64_t> idx(n), ask(n);
    for (int i = 0; i < n; ++i) idx[i] = rng() % (nrows - 1), ask[i] = idx[i] + (perturb ? 1 : 0);
    idx[0] = 0, idx[n - 1] = nrows - 2, ask[0] = perturb, ask[n - 1] = nrows - 2 + perturb;  // both ends
    std::vector<uint8_t> got((size_t)n * rb);
    rd.read(ask.data(), n, got.data());
    int bad = 0;
    for (int i = 0; i < n; ++i) bad += std::memcmp(got.data() + (size_t)i * rb, f.data(t) + idx[i] * rb, rb) != 0;
    std::printf("%s rows of %llu bytes: %d of %d read as the mapping holds them\n", q4::type_name(t.type),
                (unsigned long long)rb, n - bad, n);
    using C = std::chrono::steady_clock;
    double cold = 0.0, hot = 0.0, ahead = 0.0;
    constexpr int kRounds = 20, kRows = 64;
    for (int r = 0; r < kRounds; ++r) {
        std::vector<uint64_t> k(kRows);
        for (auto& x : k) x = rng() % nrows;
        const auto t0 = C::now();
        rd.read(k.data(), kRows, got.data());
        const auto t1 = C::now();
        rd.read(k.data(), kRows, got.data());
        const auto t2 = C::now();
        cold += std::chrono::duration<double, std::micro>(t1 - t0).count();
        hot += std::chrono::duration<double, std::micro>(t2 - t1).count();
        for (auto& x : k) x = rng() % nrows;
        rd.prefetch(k.data(), kRows);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));  // the drafter's time
        const auto t3 = C::now();
        rd.read(k.data(), kRows, got.data());
        ahead += std::chrono::duration<double, std::micro>(C::now() - t3).count();
    }
    std::printf(
        "a gather of %d rows: %.0f us new rows, %.1f us the same again, %.0f us new rows prefetched 1 ms before\n",
        kRows, cold / kRounds, hot / kRounds, ahead / kRounds);
    std::printf(bad == 0 ? "PASS\n" : "FAIL\n");
    return bad == 0 ? 0 : 1;
}
