// q4ckpt: checkpoints and the top-32 logits. A session saved after its prompt and restored there must continue with
// exactly the greedy tokens it gave the first time, also after it went elsewhere in between; with two sessions, one's
// restore leaves the other untouched. The top 32 of every row must be the 32 largest logits (the first one the argmax).
//   q4ckpt MODEL.gguf PROMPT.ids N
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"

namespace {

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("q4ckpt: cannot open " + path);
    std::vector<int32_t> ids;
    for (std::string x; std::getline(f, x, ',');) ids.push_back(std::stoi(x));
    return ids;
}

// session s's prompt in windows of 16, then n greedy tokens one at a time
void prefill(q4::Engine& e, int s, const std::vector<int32_t>& p, int32_t& next) {
    for (size_t i = 0; i < p.size(); i += 16) {
        const int T = (int)std::min<size_t>(16, p.size() - i);
        const int32_t* tk[4] = {};
        int Ts[4] = {};
        tk[s] = p.data() + i, Ts[s] = T;
        e.step_batch(tk, Ts, false);
        int32_t a[16];
        e.argmax(a);
        next = a[T - 1];
    }
}
std::vector<int32_t> greedy(q4::Engine& e, int s, int32_t next, int n) {
    std::vector<int32_t> out{next};
    while ((int)out.size() < n) {
        const int32_t* tk[4] = {};
        int Ts[4] = {};
        tk[s] = &out.back(), Ts[s] = 1;
        e.step_batch(tk, Ts, false);
        int32_t a;
        e.argmax(&a);
        out.push_back(a);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: q4ckpt MODEL.gguf PROMPT.ids N\n");
        return 2;
    }
    const auto prompt = read_ids(argv[2]);
    const int n = std::atoi(argv[3]);
    const bool perturb = std::getenv("Q4_PERTURB") != nullptr;
    q4::EngineOptions o;
    o.gguf = argv[1];
    q4::expert_options_from_env(o);
    o.slots = 2;
    o.max_ctx = std::max(2048, ((int)prompt.size() + 3 * n + 64 + 63) / 64 * 64);
    q4::Engine e(o);
    int failures = 0;
    // session 0: prompt, save, greedy; elsewhere (a second greedy run past the first); back, greedy again
    int32_t next0 = 0, next1 = 0;
    prefill(e, 0, prompt, next0);
    e.save(0, 7);
    const std::vector<int32_t> first = greedy(e, 0, next0, n);
    greedy(e, 0, first.back(), n);
    // session 1 runs the prompt cut short while session 0 is away
    prefill(e, 1, std::vector<int32_t>(prompt.begin(), prompt.end() - 3), next1);
    const std::vector<int32_t> s1 = greedy(e, 1, next1, n / 2);
    e.restore(0, 7);
    std::vector<int32_t> again = greedy(e, 0, next0, n);
    if (perturb) again[n / 2] ^= 1;
    const bool same = again == first;
    std::printf("session 0 after a restore: %s greedy tokens (%d)\n", same ? "the same" : "DIFFERENT", n);
    failures += !same;
    // session 1 continues where it was: its next greedy tokens equal a fresh run's
    {
        q4::Engine& f = e;
        f.reset(0);
        int32_t nx = 0;
        prefill(f, 0, std::vector<int32_t>(prompt.begin(), prompt.end() - 3), nx);
        const std::vector<int32_t> ref = greedy(f, 0, nx, n);
        const std::vector<int32_t> cont = greedy(e, 1, s1.back(), n - n / 2 + 1);
        const bool ok = std::equal(cont.begin() + 1, cont.end(), ref.begin() + n / 2);
        std::printf("session 1 beside session 0's restore: %s greedy tokens\n", ok ? "the same" : "DIFFERENT");
        failures += !ok;
    }
    // the top 32 of a window's rows against a full sort of its logits
    {
        const int T = 5;
        std::vector<float> lg((size_t)T * e.n_vocab()), tv(T * 32);
        std::vector<int32_t> ti(T * 32);
        e.reset();
        e.forward(prompt.data(), T, lg.data());
        e.topn(tv.data(), ti.data());
        long bad = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int> idx(e.n_vocab());
            for (int i = 0; i < e.n_vocab(); ++i) idx[i] = i;
            const float* r = lg.data() + (size_t)t * e.n_vocab();
            std::partial_sort(idx.begin(), idx.begin() + 32, idx.end(),
                              [&](int a, int b) { return r[a] > r[b] || (r[a] == r[b] && a < b); });
            for (int k = 0; k < 32; ++k) bad += ti[t * 32 + k] != idx[k] || tv[t * 32 + k] != r[idx[k]];
        }
        std::printf("top 32 of %d rows: %ld entries off\n", T, bad);
        failures += bad != 0;
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
