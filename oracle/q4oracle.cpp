// q4oracle: run Qwen4 through llama.cpp (a build with qwen4exp support) one token at a time and save named intermediate
// tensors and the logits of every position, as the reference the new engine's kernels are checked against.
//
//   q4oracle -m MODEL.gguf [llama.cpp flags...] -- IDS_FILE OUT_DIR NAME[,NAME...]
//
// IDS_FILE holds comma- or space-separated token ids. Each NAME (e.g. l_last, hc_mixed, ffn_out, ffn_moe_topk)
// matches the tensors "NAME-<layer>" (and "NAME" for whole-model ones). For every position p and every matched
// tensor, the f32 values are appended to OUT_DIR/<tensor>.f32 (tensors that are not f32 are converted; i32 ids are
// written as i32 to OUT_DIR/<tensor>.i32). OUT_DIR/logits.f32 gets one row of n_vocab per position and
// OUT_DIR/index.txt lists every file with its per-position element count. With Q4_ORACLE_FROM=N the logits rows start
// at position N (for long prompts, whose full logits would be gigabytes).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

struct Capture {
    std::vector<std::string> names;
    std::string out;
    std::map<std::string, FILE*> files;
    std::map<std::string, int64_t> elems;
    std::vector<uint8_t> buf;

    bool wanted(const char* tname) const {
        for (const auto& n : names) {
            const size_t l = n.size();
            if (std::strncmp(tname, n.c_str(), l) != 0) continue;
            if (tname[l] == '\0') return true;
            if (tname[l] == '-') {
                const char* p = tname + l + 1;
                if (*p == '\0') continue;
                bool digits = true;
                for (; *p; ++p) digits = digits && (*p >= '0' && *p <= '9');
                if (digits) return true;
            }
        }
        return false;
    }
};

static bool cb_eval(struct ggml_tensor* t, bool ask, void* user) {
    auto* c = static_cast<Capture*>(user);
    if (ask) return c->wanted(t->name);
    if (!c->wanted(t->name)) return true;
    const int64_t n = ggml_nelements(t);
    const bool is_i32 = t->type == GGML_TYPE_I32;
    std::vector<float> f;
    std::vector<int32_t> ids;
    if (ggml_is_contiguous(t)) {
        c->buf.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, c->buf.data(), 0, ggml_nbytes(t));
        if (is_i32) {
            ids.assign(reinterpret_cast<int32_t*>(c->buf.data()), reinterpret_cast<int32_t*>(c->buf.data()) + n);
        } else if (t->type == GGML_TYPE_F32) {
            f.assign(reinterpret_cast<float*>(c->buf.data()), reinterpret_cast<float*>(c->buf.data()) + n);
        } else if (t->type == GGML_TYPE_F16) {
            f.resize(n);
            for (int64_t i = 0; i < n; ++i) f[i] = ggml_fp16_to_fp32(reinterpret_cast<ggml_fp16_t*>(c->buf.data())[i]);
        } else if (t->type == GGML_TYPE_BF16) {
            f.resize(n);
            for (int64_t i = 0; i < n; ++i) f[i] = ggml_bf16_to_fp32(reinterpret_cast<ggml_bf16_t*>(c->buf.data())[i]);
        } else {
            std::fprintf(stderr, "q4oracle: %s has type %s, skipped\n", t->name, ggml_type_name(t->type));
            return true;
        }
    } else {
        // non-contiguous view: walk it element by element (f32 / i32 only)
        if (t->type != GGML_TYPE_F32 && !is_i32) {
            std::fprintf(stderr, "q4oracle: %s non-contiguous %s, skipped\n", t->name, ggml_type_name(t->type));
            return true;
        }
        // fetch the whole underlying span the view touches
        size_t last = 0;
        for (int d = 0; d < 4; ++d) last += (size_t)(t->ne[d] - 1) * t->nb[d];
        last += ggml_type_size(t->type);
        c->buf.resize(last);
        ggml_backend_tensor_get(t, c->buf.data(), 0, last);
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                        const uint8_t* p =
                            c->buf.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                        if (is_i32)
                            ids.push_back(*reinterpret_cast<const int32_t*>(p));
                        else
                            f.push_back(*reinterpret_cast<const float*>(p));
                    }
    }
    const std::string key = std::string(t->name) + (is_i32 ? ".i32" : ".f32");
    FILE*& fp = c->files[key];
    if (fp == nullptr) {
        fp = std::fopen((c->out + "/" + key).c_str(), "wb");
        c->elems[key] = n;
    }
    if (is_i32)
        std::fwrite(ids.data(), sizeof(int32_t), ids.size(), fp);
    else
        std::fwrite(f.data(), sizeof(float), f.size(), fp);
    return true;
}

int main(int argc, char** argv) {
    int sep = -1;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--") == 0) {
            sep = i;
            break;
        }
    if (sep < 0 || argc - sep - 1 != 3) {
        std::fprintf(stderr, "usage: q4oracle -m MODEL [llama flags] -- IDS_FILE OUT_DIR NAME[,NAME...]\n");
        return 2;
    }
    const std::string ids_file = argv[sep + 1], out_dir = argv[sep + 2], names = argv[sep + 3];
    std::vector<llama_token> toks;
    {
        std::ifstream in(ids_file);
        std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (char& ch : s)
            if (ch == ',') ch = ' ';
        std::istringstream ss(s);
        long v;
        while (ss >> v) toks.push_back((llama_token)v);
    }
    Capture cap;
    cap.out = out_dir;
    {
        std::stringstream ss(names);
        std::string n;
        while (std::getline(ss, n, ','))
            if (!n.empty()) cap.names.push_back(n);
    }

    common_params params;
    common_init();
    if (!common_params_parse(sep, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &cap;
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_model* model = init->model();
    llama_context* ctx = init->context();
    if (model == nullptr || ctx == nullptr) {
        std::fprintf(stderr, "q4oracle: init failed\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t from = std::getenv("Q4_ORACLE_FROM") ? std::strtoull(std::getenv("Q4_ORACLE_FROM"), nullptr, 10) : 0;
    FILE* lf = std::fopen((out_dir + "/logits.f32").c_str(), "wb");
    std::vector<int32_t> greedy;
    for (size_t p = 0; p < toks.size(); ++p) {
        llama_token tk = toks[p];
        llama_batch b = llama_batch_get_one(&tk, 1);
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "q4oracle: decode failed at %zu\n", p);
            return 1;
        }
        const float* lg = llama_get_logits_ith(ctx, -1);
        if (p >= from) std::fwrite(lg, sizeof(float), n_vocab, lf);
        int best = 0;
        for (int i = 1; i < n_vocab; ++i)
            if (lg[i] > lg[best]) best = i;
        greedy.push_back(best);
        std::fprintf(stderr, "pos %zu token %d -> argmax %d\n", p, tk, best);
    }
    std::fclose(lf);
    std::ofstream idx(out_dir + "/index.txt");
    idx << "logits.f32 " << n_vocab << "\n";
    for (auto& [k, fp] : cap.files) {
        std::fclose(fp);
        idx << k << " " << cap.elems[k] << "\n";
    }
    std::ofstream g(out_dir + "/argmax.txt");
    for (auto x : greedy) g << x << "\n";
    std::printf("positions %zu, tensors %zu\n", toks.size(), cap.files.size());
    return 0;
}
