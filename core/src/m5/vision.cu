#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "gemm.cuh"
#include "geo.hpp"
#include "kern.cuh"
#include "vision.hpp"

namespace m5 {

namespace {

using V = Vision;
constexpr float EPSV = 1e-5f;
constexpr uint64_t LW = (4ull * V::D * V::D + 3ull * V::FF * V::D) * 2;  // a block's BF16 matrices
constexpr uint64_t WB = LW + 2ull * V::D * 4;                            // a weight buffer: those and two norms

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

// patches [n][PK]: patch (pr, pc)'s channel c, row kh, column kw at c 196 + kh 14 + kw, zeros past 588
__global__ void k_im2col(const float* img, int h, int w, float* out) {
    const int p = blockIdx.x, pw = w / V::P, pr = p / pw, pc = p % pw;
    for (int k = threadIdx.x; k < V::PK; k += blockDim.x) {
        float v = 0.f;
        if (k < 3 * V::P * V::P) {
            const int c = k / (V::P * V::P), kh = k / V::P % V::P, kw = k % V::P;
            v = img[(size_t(c) * h + pr * V::P + kh) * w + pc * V::P + kw];
        }
        out[size_t(p) * V::PK + k] = v;
    }
}

__global__ void k_to_bf(const float* x, int xs, int cols, uint16_t* y, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) y[size_t(t) * cols + c] = to_bf(x[size_t(t) * xs + c]);
}

// 2D RoPE on rows of D (NH heads of HD) as complex pairs: pair i of a patch at (row, col) turns by row f(2i) for the
// first HD / 4 pairs, by col f(2(i - HD / 4) + 1) for the rest, f(k) = 10000^(-2k / HD)
__global__ void k_rope2d(float* x, int pw) {
    const int p = blockIdx.x, row = p / pw, col = p % pw;
    for (int e = threadIdx.x; e < V::D / 2; e += blockDim.x) {
        const int i = e % (V::HD / 2), q = V::HD / 4;
        const int k = i < q ? 2 * i : 2 * (i - q) + 1;
        const double a = (i < q ? row : col) * pow(10000.0, -2.0 * k / V::HD);
        double s, c;
        sincos(a, &s, &c);
        float* z = x + size_t(p) * V::D + 2 * e;
        const float re = z[0], im = z[1];
        z[0] = float(re * c - im * s), z[1] = float(re * s + im * c);
    }
}

// K as BF16 [NH][npad][HD] (rows past n zero) and V transposed as BF16 [NH][HD][npad] (columns past n zero)
__global__ void k_heads(const float* k, const float* v, int n, int npad, uint16_t* kb, uint16_t* vt) {
    const int j = blockIdx.x, hh = blockIdx.y;
    for (int d = threadIdx.x; d < V::HD; d += blockDim.x) {
        const bool in = j < n;
        kb[(size_t(hh) * npad + j) * V::HD + d] = in ? to_bf(k[size_t(j) * V::D + hh * V::HD + d]) : 0;
        vt[(size_t(hh) * V::HD + d) * npad + j] = in ? to_bf(v[size_t(j) * V::D + hh * V::HD + d]) : 0;
    }
}

// each row's softmax of scale * S over its first n scores, as BF16 (zeros past n)
__global__ void k_softmax(const float* S, int npad, int n, float scale, uint16_t* P) {
    const float* s = S + size_t(blockIdx.x) * npad;
    uint16_t* p = P + size_t(blockIdx.x) * npad;
    __shared__ float red[32];
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, s[j] * scale);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = -INFINITY;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) z += __expf(s[j] * scale - m);
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = z;
    __syncthreads();
    z = 0.f;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) z += red[w];
    const float inv = 1.f / z;
    for (int j = threadIdx.x; j < npad; j += blockDim.x) p[j] = j < n ? to_bf(__expf(s[j] * scale - m) * inv) : 0;
}

__global__ void k_swiglu(const float* g, const float* u, uint16_t* y, size_t total) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) y[i] = to_bf(g[i] / (1.f + __expf(-g[i])) * u[i]);
}

__global__ void k_gelu_tanh(const float* x, uint16_t* y, size_t total) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = x[i];
    y[i] = to_bf(0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))));
}

// the 2 x 2 merge: row (bi, bj) of m holds channel c of patch (2 bi + kh, 2 bj + kw) at c 4 + kh 2 + kw
__global__ void k_merge(const float* x, int pw, float* m) {
    const int cell = blockIdx.x, cw = pw / V::MERGE, bi = cell / cw, bj = cell % cw;
    for (int e = threadIdx.x; e < 4 * V::D; e += blockDim.x) {
        const int c = e / 4, kh = e / 2 % 2, kw = e % 2;
        m[size_t(cell) * 4 * V::D + e] = x[size_t((2 * bi + kh) * pw + 2 * bj + kw) * V::D + c];
    }
}

std::vector<float> f32(const Tensor& t) {
    std::vector<float> v(size_t(t.numel()));
    const uint16_t* s = reinterpret_cast<const uint16_t*>(t.data);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t u = uint32_t(s[i]) << 16;
        std::memcpy(&v[i], &u, 4);
    }
    return v;
}

uint64_t al(uint64_t b) {
    return (b + 255) / 256 * 256;
}

}  // namespace

Vision::Vision(const Checkpoint& c) : c_(c) {
    t("vision_encoder.patch_conv.weight", {D, 3, P, P});
    t("vision_encoder.ln_pre.weight", {D});
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        for (const char* m : {"wq", "wk", "wv", "wo"}) t(p + "attention." + m + ".weight", {D, D});
        t(p + "feed_forward.w1.weight", {FF, D});
        t(p + "feed_forward.w3.weight", {FF, D});
        t(p + "feed_forward.w2.weight", {D, FF});
        t(p + "attention_norm.weight", {D});
        t(p + "ffn_norm.weight", {D});
    }
    t("pre_mm_projector_norm.weight", {D});
    t("patch_merger.merging_layer.weight", {D, 4 * D});
    t("vision_language_adapter.w_in.weight", {geo::E, D});
    t("vision_language_adapter.w_out.weight", {geo::E, geo::E});
}

const Tensor& Vision::t(const std::string& name, const std::vector<int64_t>& shape) const {
    return c_.get(name, DType::BF16, shape);
}

uint64_t Vision::work_bytes(int h, int w) {
    const uint64_t n = uint64_t(h / P) * (w / P), npad = (n + 31) / 32 * 32;
    return 2 * al(WB) + 6 * al(n * D * 4) + 2 * al(uint64_t(NH) * npad * HD * 2) + al(n * PK * 4) +
           al(std::max({n * PK, n * D, uint64_t(CHUNK) * FF, CHUNK * npad}) * 2) + al(CHUNK * npad * 4) +
           2 * al(uint64_t(CHUNK) * FF * 4);
}

void Vision::encode(const float* pixels, int h, int w, uint8_t* work, float* out, cudaStream_t st, int layers) const {
    if (h <= 0 || w <= 0 || h % CELL || w % CELL || h > MAXSIDE + CELL || w > MAXSIDE + CELL)
        throw std::runtime_error("vision: image sides must be multiples of 28 up to 1540");
    if (layers < 0 || layers > LAYERS) throw std::runtime_error("vision: 0 to 30 blocks");
    const int ph = h / P, pw = w / P, n = ph * pw, npad = (n + 31) / 32 * 32, cells = n / (MERGE * MERGE);
    uint8_t* at = work;
    auto take = [&](uint64_t b) {
        uint8_t* p = at;
        at += al(b);
        return p;
    };
    uint8_t* wb[2] = {take(WB), take(WB)};
    float *x = reinterpret_cast<float*>(take(uint64_t(n) * D * 4)),
          *hn = reinterpret_cast<float*>(take(uint64_t(n) * D * 4));
    float *q = reinterpret_cast<float*>(take(uint64_t(n) * D * 4)),
          *k = reinterpret_cast<float*>(take(uint64_t(n) * D * 4));
    float *v = reinterpret_cast<float*>(take(uint64_t(n) * D * 4)),
          *o = reinterpret_cast<float*>(take(uint64_t(n) * D * 4));
    uint16_t* kb = reinterpret_cast<uint16_t*>(take(uint64_t(NH) * npad * HD * 2));
    uint16_t* vt = reinterpret_cast<uint16_t*>(take(uint64_t(NH) * npad * HD * 2));
    float* patches = reinterpret_cast<float*>(take(uint64_t(n) * PK * 4));
    uint16_t* xb = reinterpret_cast<uint16_t*>(
        take(std::max({uint64_t(n) * PK, uint64_t(n) * D, uint64_t(CHUNK) * FF, uint64_t(CHUNK) * npad}) * 2));
    float* S = reinterpret_cast<float*>(take(uint64_t(CHUNK) * npad * 4));
    float *g = reinterpret_cast<float*>(take(uint64_t(CHUNK) * FF * 4)),
          *u = reinterpret_cast<float*>(take(uint64_t(CHUNK) * FF * 4));
    if (uint64_t(at - work) > work_bytes(h, w)) throw std::runtime_error("vision: work buffer layout overflows");

    // weights: block l's in buffer l % 2, uploaded on `up` once the block two before is done with the buffer
    cudaStream_t up;
    cudaEvent_t ready[2], done[2];
    ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "stream");
    for (int i = 0; i < 2; ++i) {
        ck(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event");
        ck(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming), "event");
        ck(cudaEventRecord(done[i], st), "event");
    }
    std::vector<float> norms[2];
    auto upload = [&](int b, const std::vector<std::pair<const Tensor*, uint64_t>>& mats, const Tensor* n0,
                      const Tensor* n1) {
        ck(cudaStreamWaitEvent(up, done[b], 0), "wait");
        for (const auto& [m, off] : mats)
            ck(cudaMemcpyAsync(wb[b] + off, m->data, m->bytes, cudaMemcpyHostToDevice, up), "upload");
        norms[b].clear();
        for (const Tensor* nt : {n0, n1})
            if (nt) {
                const std::vector<float> f = f32(*nt);
                norms[b].insert(norms[b].end(), f.begin(), f.end());
            }
        if (!norms[b].empty())
            ck(cudaMemcpyAsync(wb[b] + LW, norms[b].data(), norms[b].size() * 4, cudaMemcpyHostToDevice, up), "norms");
        ck(cudaEventRecord(ready[b], up), "event");
    };
    auto use = [&](int b) { ck(cudaStreamWaitEvent(st, ready[b], 0), "wait"); };
    auto mm = [&](const uint8_t* wt, int rows, int cols, const uint16_t* X, int T, float* Y, int ys) {
        gemm(GemmW{WFmt::BF16, rows, cols, wt, nullptr, nullptr, 1}, X, cols, T, Y, ys, st);
    };
    auto block_mats = [&](int l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        std::vector<std::pair<const Tensor*, uint64_t>> m;
        uint64_t off = 0;
        for (const char* nm : {"attention.wq", "attention.wk", "attention.wv", "attention.wo"}) {
            m.push_back({&t(p + nm + ".weight", {D, D}), off});
            off += uint64_t(D) * D * 2;
        }
        m.push_back({&t(p + "feed_forward.w1.weight", {FF, D}), off});
        m.push_back({&t(p + "feed_forward.w3.weight", {FF, D}), off + uint64_t(FF) * D * 2});
        m.push_back({&t(p + "feed_forward.w2.weight", {D, FF}), off + 2ull * FF * D * 2});
        return std::make_pair(m, p);
    };

    // the patch convolution: the kernel as rows of PK (zero-padded), in buffer 1 while block 0 uploads into buffer 0
    {
        const Tensor& cw = t("vision_encoder.patch_conv.weight", {D, 3, P, P});
        ck(cudaMemsetAsync(wb[1], 0, uint64_t(D) * PK * 2, up), "conv");
        ck(cudaMemcpy2DAsync(wb[1], PK * 2, cw.data, 3 * P * P * 2, 3 * P * P * 2, D, cudaMemcpyHostToDevice, up),
           "conv");
        norms[1] = f32(t("vision_encoder.ln_pre.weight", {D}));
        ck(cudaMemcpyAsync(wb[1] + LW, norms[1].data(), D * 4, cudaMemcpyHostToDevice, up), "ln_pre");
        ck(cudaEventRecord(ready[1], up), "event");
    }
    if (layers > 0) {
        const auto [m, p] = block_mats(0);
        upload(0, m, &t(p + "attention_norm.weight", {D}), &t(p + "ffn_norm.weight", {D}));
    }
    float* dpix;
    ck(cudaMallocAsync(&dpix, uint64_t(3) * h * w * 4, st), "pixels");
    ck(cudaMemcpyAsync(dpix, pixels, uint64_t(3) * h * w * 4, cudaMemcpyHostToDevice, st), "pixels");
    k_im2col<<<n, 256, 0, st>>>(dpix, h, w, patches);
    k_to_bf<<<n, 256, 0, st>>>(patches, PK, PK, xb, n);
    use(1);
    mm(wb[1], D, PK, xb, n, o, D);
    rms(o, D, reinterpret_cast<const float*>(wb[1] + LW), x, D, D, 1, n, EPSV, st);
    ck(cudaEventRecord(done[1], st), "event");
    ck(cudaFreeAsync(dpix, st), "pixels");

    const float scale = 1.f / std::sqrt(float(HD));
    for (int l = 0; l < layers; ++l) {
        const int b = l & 1;
        if (l + 1 < layers) {
            const auto [m, p] = block_mats(l + 1);
            upload(b ^ 1, m, &t(p + "attention_norm.weight", {D}), &t(p + "ffn_norm.weight", {D}));
        }
        use(b);
        const uint8_t* W = wb[b];
        const float* nrm = reinterpret_cast<const float*>(W + LW);
        rms(x, D, nrm, hn, D, D, 1, n, EPSV, st);
        k_to_bf<<<n, 256, 0, st>>>(hn, D, D, xb, n);
        mm(W, D, D, xb, n, q, D);
        mm(W + uint64_t(D) * D * 2, D, D, xb, n, k, D);
        mm(W + 2ull * D * D * 2, D, D, xb, n, v, D);
        k_rope2d<<<n, 256, 0, st>>>(q, pw);
        k_rope2d<<<n, 256, 0, st>>>(k, pw);
        k_heads<<<dim3(npad, NH), HD, 0, st>>>(k, v, n, npad, kb, vt);
        for (int hh = 0; hh < NH; ++hh)
            for (int c0 = 0; c0 < n; c0 += CHUNK) {
                const int mrows = std::min(CHUNK, n - c0);
                k_to_bf<<<mrows, 128, 0, st>>>(q + size_t(c0) * D + hh * HD, D, HD, xb, mrows);
                mm(reinterpret_cast<const uint8_t*>(kb + size_t(hh) * npad * HD), npad, HD, xb, mrows, S, npad);
                k_softmax<<<mrows, 256, 0, st>>>(S, npad, n, scale, xb);
                mm(reinterpret_cast<const uint8_t*>(vt + size_t(hh) * HD * npad), HD, npad, xb, mrows,
                   o + size_t(c0) * D + hh * HD, D);
            }
        k_to_bf<<<n, 256, 0, st>>>(o, D, D, xb, n);
        mm(W + 3ull * D * D * 2, D, D, xb, n, hn, D);
        add(x, D, hn, D, D, n, st);
        rms(x, D, nrm + D, hn, D, D, 1, n, EPSV, st);
        for (int c0 = 0; c0 < n; c0 += CHUNK) {
            const int mrows = std::min(CHUNK, n - c0);
            k_to_bf<<<mrows, 256, 0, st>>>(hn + size_t(c0) * D, D, D, xb, mrows);
            mm(W + 4ull * D * D * 2, FF, D, xb, mrows, g, FF);
            mm(W + 4ull * D * D * 2 + uint64_t(FF) * D * 2, FF, D, xb, mrows, u, FF);
            const size_t tot = size_t(mrows) * FF;
            k_swiglu<<<(tot + 255) / 256, 256, 0, st>>>(g, u, xb, tot);
            mm(W + 4ull * D * D * 2 + 2ull * FF * D * 2, D, FF, xb, mrows, o + size_t(c0) * D, D);
        }
        add(x, D, o, D, D, n, st);
        ck(cudaEventRecord(done[b], st), "event");
    }

    // the norm, the 2 x 2 merge and the adapter, their weights in the buffer the last block did not use
    const int b = layers & 1;
    upload(b,
           {{&t("patch_merger.merging_layer.weight", {D, 4 * D}), 0},
            {&t("vision_language_adapter.w_in.weight", {geo::E, D}), uint64_t(D) * 4 * D * 2},
            {&t("vision_language_adapter.w_out.weight", {geo::E, geo::E}),
             uint64_t(D) * 4 * D * 2 + uint64_t(geo::E) * D * 2}},
           &t("pre_mm_projector_norm.weight", {D}), nullptr);
    use(b);
    const uint8_t* W = wb[b];
    rms(x, D, reinterpret_cast<const float*>(W + LW), hn, D, D, 1, n, EPSV, st);
    k_merge<<<cells, 256, 0, st>>>(hn, pw, q);
    k_to_bf<<<cells, 256, 0, st>>>(q, 4 * D, 4 * D, xb, cells);
    mm(W, D, 4 * D, xb, cells, k, D);
    k_to_bf<<<cells, 256, 0, st>>>(k, D, D, xb, cells);
    mm(W + uint64_t(D) * 4 * D * 2, geo::E, D, xb, cells, v, geo::E);
    const size_t tot = size_t(cells) * geo::E;
    k_gelu_tanh<<<(tot + 255) / 256, 256, 0, st>>>(v, xb, tot);
    mm(W + uint64_t(D) * 4 * D * 2 + uint64_t(geo::E) * D * 2, geo::E, geo::E, xb, cells, out, geo::E);
    ck(cudaGetLastError(), "kernels");
    ck(cudaStreamSynchronize(st), "encode");
    ck(cudaStreamSynchronize(up), "upload");
    for (int i = 0; i < 2; ++i) cudaEventDestroy(ready[i]), cudaEventDestroy(done[i]);
    cudaStreamDestroy(up);
}

}  // namespace m5
