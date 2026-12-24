#include "engine_impl.cuh"

namespace q4 {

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
        I.ple_reader = std::make_unique<RowReader>(I.f.path(), I.f.file_offset(*I.ple_table), (uint32_t)I.ple_rb);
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
    if (o.cpu_experts > 0 && !home.empty()) moe_use_cpu(I.ms, o.cpu_experts);
    if (o.count_experts || o.adapt_experts) I.decode_routes = dalloc<unsigned long long>(I.L.size() * kExperts);
    const size_t chunks = std::max(o.prefill_chunks, 1), ntap = std::max<size_t>(o.taps.size(), 1);
    const size_t toks = chunks * kChunk;
    I.mc = moe_chunk_alloc((int)std::min<size_t>(chunks, 4) * kChunk);
    I.group_cap = (int)chunks;
    I.cb = {dalloc<int32_t>(toks),     dalloc<StepRows>(chunks * Impl::CW),
            dalloc<StepRows>(chunks),  dalloc<uint8_t>(std::max<size_t>(toks * 16 * I.ple_rb, 1)),
            dalloc<float>(toks * HCD), dalloc<float>(toks * NE),
            dalloc<float>(toks * 512), dalloc<float>(toks * NE),
            dalloc<float>(toks * NE),  dalloc<float>(toks * ntap * NE)};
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
    I.q5sums = dalloc<float>((size_t)Impl::CW * 4096 / 2);
    I.xb_f = dalloc<uint4>(Impl::CW * bact_bytes(NE) / 16);
    I.hcc = hc_chunk_alloc(kChunk);
    if (o.prefill_chunks > 1) {
        for (auto& g : I.group_stage) {
            g.chunks.resize(chunks);
            for (auto& c : g.chunks) {
                ck(cudaMallocHost(&c.tok, kChunk * sizeof(int32_t)), "pinned");
                ck(cudaMallocHost(&c.rows, Impl::CW * sizeof(StepRows)), "pinned");
                ck(cudaMallocHost(&c.all, sizeof(StepRows)), "pinned");
            }
            ck(cudaMallocHost(&g.ple, std::max<size_t>(toks * 16 * I.ple_rb, 1)), "pinned");
            ck(cudaEventCreateWithFlags(&g.copied, cudaEventDisableTiming), "event");
        }
    }
    if (o.adapt_experts && !home.empty()) {
        std::vector<MoeWeights*> layers;
        uint64_t staged = 0;
        for (auto& l : I.L) layers.push_back(&l.moe), staged = std::max(staged, l.moe.host_bytes);
        I.adapter.watch(layers);
        if (chunks > 1) {
            I.adapter.lend(I.staging, staged);
            // a lone chunk uses the first chunk's rows of these
            const size_t c0 = kChunk, rest = (chunks - 1) * kChunk * sizeof(float);
            I.adapter.lend(I.cb.res + c0 * HCD, rest * HCD);
            for (float* p : {I.cb.mixed, I.cb.moey, I.cb.ple}) I.adapter.lend(p + c0 * NE, rest * NE);
            I.adapter.lend(I.cb.tap + c0 * ntap * NE, rest * ntap * NE);
            for (const auto& [p, bytes] : moe_chunk_tail(I.mc)) I.adapter.lend(p, bytes);
        }
    }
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

}  // namespace q4
