#include "engine_impl.cuh"

namespace q4 {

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
    return p_->cb.tap;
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

}  // namespace q4
