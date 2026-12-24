#include "engine_impl.cuh"

namespace q4 {

void Engine::Impl::stage_chunk(ChunkStage& c, int sl, int pos, const int32_t* tokens, int C) {
    std::memcpy(c.tok, tokens, C * sizeof(int32_t));
    for (int w = 0; w < C / MAXT; ++w) {
        StepRows& R = c.rows[w];
        R = StepRows{};
        R.T[sl] = MAXT;
        R.pos[sl] = pos + w * MAXT;
        R.ahead[sl] = C - (w + 1) * MAXT;
        for (int s = 0, r = 0; s < MAXS; ++s) R.r0[s] = r, r += R.T[s];
        for (int t = 0; t < MAXT; ++t) R.rpos[t] = R.pos[sl] + t, R.rslot[t] = sl;
    }
    *c.all = StepRows{};
    c.all->T[sl] = C;
    c.all->pos[sl] = pos;
    for (int s = 0, r = 0; s < MAXS; ++s) c.all->r0[s] = r, r += c.all->T[s];
}

void Engine::Impl::upload_chunk(const ChunkStage& c, int C, const uint8_t* ple) {
    ck(cudaMemcpyAsync(tok_c, c.tok, C * sizeof(int32_t), cudaMemcpyHostToDevice, st), "tokens");
    ck(cudaMemcpyAsync(rows_c, c.rows, C / MAXT * sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
    ck(cudaMemcpyAsync(rows_all, c.all, sizeof(StepRows), cudaMemcpyHostToDevice, st), "rows");
    if (ple_table != nullptr)
        ck(cudaMemcpyAsync(ple_raw_c, ple, (size_t)C * 16 * ple_rb, cudaMemcpyHostToDevice, st), "ple upload");
}

void Engine::Impl::use_chunk(int k) {
    const size_t t = group_at[k];
    tok_c = cb.tok + t, rows_c = cb.rows + t / MAXT, rows_all = cb.all + k;
    ple_raw_c = cb.ple_raw + t * 16 * ple_rb;
    res_c = cb.res + t * HCD, mixed_c = cb.mixed + t * NE, loinj_c = cb.loinj + t * 512, moey_c = cb.moey + t * NE;
    ple_c = cb.ple + t * NE, tap_c = cb.tap + t * std::max<size_t>(opt.taps.size(), 1) * NE;
}

void Engine::Impl::group_body() {
    const std::vector<int>& at = group_at;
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
            chunk_to_experts(il, size(k));
        }
        if (staged) ck(cudaStreamWaitEvent(st, stage_ready, 0), "stage");
        const MoeWeights v = staged ? moe_staged(w) : w;
        // adjacent chunks together, as many as mc takes: each expert's weights are read once for them
        for (int k = 0, e; k < g; k = e) {
            for (e = k + 1; e < g && at[e + 1] - at[k] <= mc.cap;) ++e;
            use_chunk(k);
            moe_forward_chunk(v, mixed_c, at[e] - at[k], mc, moey_c, st);
        }
    }
    use_chunk(g - 1);
    chunk_end(size(g - 1));
    res = r0, mixed = m0, loinj = l0, ple_e = p0, rows = s0;
}

void Engine::Impl::group_rows(int sl, const int32_t* tokens, int n, uint8_t* raw) {
    const std::vector<int32_t>& h = ses[sl].history;
    const int before = (int)h.size();
    const auto x = [&](int i) { return i < before ? h[i] : tokens[i - before]; };
    std::vector<uint64_t> idx((size_t)n * 16);
    for (int t = 0; t < n; ++t) ngram_rows(x, before + t + 1, &idx[(size_t)t * 16]);
    const auto t0 = std::chrono::steady_clock::now();
    ple_reader->read(idx.data(), n * 16, raw);
    ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::Impl::group(int sl, const int32_t* tokens, int n) {
    if (mode == Recur::Verify) throw std::runtime_error("engine: accept() the verified window before a prefill");
    if (staging == nullptr || n < 1 || Engine::group_size(n, group_cap) != n)
        throw std::runtime_error("engine: a prompt group is group_size tokens of up to prefill_chunks chunks");
    Session& se = ses[sl];
    if (se.position + n > cap(sl)) throw std::runtime_error("engine: past the session's cells");
    adapter.take_back(st);
    host_need(sl, se.position + n);
    GroupStage& g = group_stage[group_next];
    group_next ^= 1;
    ck(cudaEventSynchronize(g.copied), "group staging");
    if (ple_table != nullptr) group_rows(sl, tokens, n, g.ple);
    const int pos0 = se.position;
    se.window_start = pos0;
    se.history.insert(se.history.end(), tokens, tokens + n);
    group_at.clear();
    for (int at = 0; at < n; at += kChunk) group_at.push_back(at);
    group_at.push_back(n);
    for (int k = 0; k + 1 < (int)group_at.size(); ++k) {
        const int at = group_at[k], C = group_at[k + 1] - at;
        stage_chunk(g.chunks[k], sl, pos0 + at, tokens + at, C);
        use_chunk(k);
        upload_chunk(g.chunks[k], C, g.ple + (size_t)at * 16 * ple_rb);
    }
    ck(cudaEventRecord(g.copied, st), "group staging");
    // launched as it goes: a group's graph holds about 100 MiB of VRAM for each size, and the launches cost little
    // beside the second or so a group takes
    group_body();
    use_chunk(0);
    mode = Recur::Step;
    window_T = MAXT;
    se.position += n;
    se.reached = std::max(se.reached, se.position);
}

void engine_options_from_env(EngineOptions& o) {
    if (const char* v = std::getenv("Q4_EXPERT_VRAM_MIB")) o.expert_vram_mib = std::atoi(v);
    if (const char* v = std::getenv("Q4_EXPERT_PROFILE")) o.expert_profile = v;
    if (const char* v = std::getenv("Q4_PREFILL_CHUNKS")) o.prefill_chunks = std::atoi(v);
    if (const char* v = std::getenv("Q4_EXPERT_ADAPT")) o.adapt_experts = std::atoi(v) != 0;
    if (const char* v = std::getenv("Q4_CPU_EXPERTS")) o.cpu_experts = std::atoi(v);
    if (const char* v = std::getenv("Q4_ATTN_TOK")) o.row_attention = std::atoi(v) != 0;
}

void Engine::prefill_group(int slot, const int32_t* tokens, int n) {
    if (slot < 0 || slot >= p_->slots) throw std::runtime_error("engine: no such session");
    p_->group(slot, tokens, n);
}

int Engine::group_chunks() const {
    return p_->group_cap;
}

std::vector<uint64_t> Engine::expert_counts() const {
    if (p_->decode_routes == nullptr) throw std::runtime_error("engine: expert_counts without count_experts");
    std::vector<uint64_t> c(p_->L.size() * kExperts);
    ck(cudaStreamSynchronize(p_->st), "counts");
    ck(cudaMemcpy(c.data(), p_->decode_routes, c.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "counts");
    return c;
}

std::vector<uint8_t> Engine::expert_tiers() const {
    std::vector<uint8_t> t;
    for (const auto& l : p_->L)
        for (int e = 0; e < kExperts; ++e) t.push_back(moe_in_vram(l.moe, e) ? 0 : moe_loaned(l.moe, e) ? 1 : 2);
    return t;
}

int Engine::adapt_experts(int max_swaps) {
    if (!p_->opt.adapt_experts || p_->opt.expert_vram_mib <= 0) return 0;
    return p_->adapter.adapt(expert_counts(), max_swaps, p_->st);
}

}  // namespace q4
