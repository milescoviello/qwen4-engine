# qwen4-engine: design

A decode engine for one model on one GPU: Qwen4-35B-A3B (an uncensored fine-tune, IQ4_NL or IQ4_XS GGUF) on the RTX 5090
Laptop GPU (sm_120, 82 SMs, 24 GB). Goals: about 600 tok/s on code in one session with a 1M window, and 1000 tok/s in
all for four sessions of 262k, with output equal to the current engine (Strata) up to rounding.

## Requirements

- Speed: judged on both a short code prompt (greedy, ~1,000 tokens) and real agent sessions (sampling, real session
  contexts); neither may regress against Strata, and prefill may not either.
- Context: 1M tokens (K/V that does not fit VRAM beside the weights streams from pinned RAM).
- RAM: at most 12 GB of system RAM for the engine, pinned K/V copies included. The PLE table is not read in ahead:
  its rows come from the file as steps ask for them and stay only as long as the page cache keeps them.
- Up to four sessions batched in one step: every row-wise kernel reads the weights once for all of them; the
  recurrent states, K/V, selection and drafter ring are per session, located through the step's row table. One drafter
  pass drafts every session's block (up to 32 rows) the same way.
- Drafter: any precision, tuning or retraining; it never changes the output.
- Server in Rust: Anthropic Messages and OpenAI chat completions, streaming, tool calls, thinking on/off, caching.
- Weights: the 4-bit matrices IQ4_NL (an fp16 scale per 32 weights) or IQ4_XS (a 6-bit scale per 32 under an fp16
  one per 256), quantized with an imatrix from a Q8_0 or BF16 release; llama.cpp on the same file is the oracle.
- Images: the vision tower (mmproj BF16).
- Smaller cards (a 12 GB sm_89 RTX 4070 Ti): the most routed experts in VRAM by a usage profile, the rest in pinned host
  memory read by the same kernels over PCIe; no thread-block clusters below sm_90 (the prompt chunk's experts run as
  two launches), and kernels sized by the SM count. The sm_120 build's code stays the same.
- Becomes the serving default only when it beats Strata on both benchmarks and passes KL, recall and refusal checks.

## Why a new engine

Strata and Basalt both sit near 340-360 tok/s on code on this GPU. Their decode step runs hundreds of separate kernels.
Profiles show long stretches with one small kernel on the GPU, memory reads far below peak, and gaps between launches. The
fix is a decode path built around persistent kernels that stream each layer's weights at close to full memory speed.
Retrofitting that into a general engine fought its structure (a Strata GDN megakernel came out slower).

## Languages

- GPU: CUDA C++ (sm_120), inline PTX where needed (mma, cp.async, e4m3/e2m1 converts, grid-wide sync).
- Host: Rust (server, tokenizer, chat template, scheduling, caching), calling the CUDA C++ core through a C ABI.

## Model math per decode token

State per token: a residual of hc_count = 4 streams x 2048 (8192 floats).

Per layer (40 layers: 30 GDN "linear_attention", 10 QSA "full_attention" at every 4th layer, indices 3, 7, ..., 39):

1. PLE (layer 1 only, `ple_layer_ids = [2]`): hashed 2- and 3-gram ids (16 heads, primes ~10M each) -> rows of
   128 values from the 160M-row table (Q5_0, 13.1 GiB, host RAM; the host copies a step's rows as stored, the GPU
   dequantizes them) -> key (8192) and value (2048) projections ->
   per-stream gate from normalized key x normalized residual -> sigmoid-gated value per stream + a dilated (3) depthwise
   causal conv (kernel 4, silu) on its norm -> added to the residual.
2. Attention hyper-connection (`GatedResidual`): grouped RMS norm of the 4 streams (weight 1 + w), down 8192 -> 256,
   silu(x / 4), up 256 -> 8192, sigmoid, multiply the normed streams, mean over the 4 streams -> 2048 input. Inject
   weights 2 sigmoid(inject(normed) / 4), 4 values.
3. Mixer:
   - GDN: in_proj_qkv 2048 -> 8192 (q 2048, k 2048, v 4096), z 2048 -> 4096, b and a 2048 -> 32. Depthwise causal conv
     (kernel 4) + silu on qkv. q, k L2-normalized, q / sqrt(128); 16 k heads shared by 32 v heads. Per v head: state
     S (128 x 128) decays by exp(-exp(A_log) softplus(a + dt_bias)), delta = (v - S^T k) sigmoid(b), S += k delta^T,
     out = S^T q. Gated RMS norm (per 128, weight w) times sigmoid(z). out_proj 4096 -> 2048.
   - QSA: q_proj 2048 -> 16 heads x (256 q + 256 gate); k, v 2048 -> 2 x 256; q and k RMS-normed per head; partial
     M-RoPE (64 of 256 dims, sections 11/11/10, interleaved, theta 1e7). Indexer: 2048 -> 4 x 128 q + 1 x 128 k;
     keys pooled by mean over groups of 4 tokens, RMS-normed, roped at the group start; score per group =
     sum over the 4 heads of relu(q . k) / sqrt(128); top budget / 4 groups (+ the unfinished tail group) are the
     attended tokens. Attention: GQA 16 q heads over 2 kv heads, softmax over the selected tokens, times
     sigmoid(gate), o_proj 4096 -> 2048. Budget 2,048 tokens (the checkpoint's `indexer_budget`, the GGUF's
     `attention.indexer.top_k`; Strata uses the same), so 512 groups + the unfinished tail: at most 2,051 tokens.
4. Inject: residual = streams + inject_w[s] * mixer_out (per stream s).
5. MLP hyper-connection: same as 2.
6. MoE: router 2048 -> 256 (F32), softmax, top 8, renormalized. 8 experts SwiGLU 2048 -> 512 -> 2048 weighted, plus
   a shared expert (512) times sigmoid(shared_gate . x). Inject as in 4.

After the last layer: the mixer hyper-connection (no inject) -> final norm -> head 2048 -> 248,320.

Drafting: DFlash2 block drafter (5 layers, block 8, reads target layers 19, 23, 27, 31, 35), verified by the target in
one window of up to 16 tokens. A copy from the session's own context (where its last 4 tokens appeared before, at
least 8 matching, up to 15 tokens) replaces the drafts when it agrees with every draft the drafter is sure of (or the
drafter doubts its first) and runs longer: agent sessions repeat files, tool output and code. When a session samples,
its drafts are drawn from the drafter's own distribution q (its 16 candidates at the session's temperature, top-k and
top-p) and each is kept with min(1, p / q), a rejection drawn from max(0, p - q) (speculative sampling): a token is kept
with 1 - TV(p, q) rather than p of the drafter's best, and the output follows p exactly. The copy is checked against the
drafter's greedy walk, which the draws do not touch, so the drafts left are still draws from q. Drafter weights never
change the output (every token is checked by the target), so the drafter may be stored in any precision. It was trained against the base model; `train/` fine-tunes it on this target's own
greedy continuations (block cross-entropy over the draft vocabulary plus the selector's over its 16 candidates).

## Byte budget per verify round (code prompt, measured on Strata 12-08)

Strata direct engine, code prompt, 1024 greedy tokens: 319 rounds, window 4.3 tokens, 3.21 tokens per round,
8.87 ms per round, 362 tok/s.

| Read every round | GB |
|---|---|
| Dense weights (qkv/gate, out, q/k/v/o, routers, shared experts, indexer) | 1.05 |
| Hyper-connection matrices (BF16) | 0.68 |
| Output head (Q6_K) | 0.42 |
| Routed experts: ~28 distinct per layer x 40 x 1.77 MB (IQ4_NL; 1.67 MB IQ4_XS) | 1.98 |
| GDN state read + write (30 x 2 x 2.1 MB) | 0.13 |
| Drafter (Q8_0) | ~0.5 |
| Total | ~4.8 |

At the card's measured 862 GB/s: 5.4 ms. At 92% of it: 5.9 ms.

| Engine at | Step | Code tok/s (3.21 tokens/round) |
|---|---|---|
| Strata today | 8.87 ms | 362 |
| 92% of memory speed | 5.9 ms | ~545 |
| 100% | 5.4 ms | ~595 |
| 92%, drafter at 4 bits (-0.27 GB) | 5.6 ms | ~570 |

600 needs the step near full memory speed AND a few percent more accepted tokens per round (drafter work; output
unchanged).

## Kernel plan

The decode window is T = 1..16 tokens. Every weight matrix is read once per round and applied to all T tokens.

- One persistent cooperative kernel per layer (or per layer half: attention side, MLP side), all SMs, grid-wide
  barriers between phases. Weights for the next phase are prefetched into L2 / shared memory while the current phase
  finishes, so the memory system never idles at a phase boundary.
- GEMV-style phases split by output rows across all SMs, IQ4_NL / IQ4_XS / Q5_K / Q6_K decode in registers,
  activations in shared memory (T x 2048 floats = 72 KB at T = 9).
- Experts: the router's top-8 per token, union per layer, one work list; each SM streams whole experts
  (gate+up then down) so expert bytes are read once.
- Hyper-connection mix: one cooperative kernel, two grid barriers. The down/inject projection runs on res * norm
  beside the per-stream RMS (each K chunk lies in one stream, so its inverse RMS scales the partial sums), then the
  ordered reduction with silu, then the up projection with the stream mix as its epilogue.
- GDN state stays in fp32, read and written once per round per layer, all T tokens stepped while it is in registers.
- QSA: pooled indexer keys are stored as E4M3 bytes and the queries scored as E4M3 values (the indexer's trained
  format), on the FP8 tensor cores; raw keys live in a 32-row ring until their group completes. Once a token sees
  more than 512 complete groups, one pass scores every group for the window's tokens (with a histogram of the
  scores' top bits), blocks per token mark the groups above the boundary bin and collect those in it, the token's
  last block takes its exact top 512 (radix rounds over the collected keys, ties to the lower group), and the
  attention reads the union of the window's picks plus its own groups, each cell visible to the tokens that picked
  its group. Below that every group is picked and the union stays implicit.
- K/V cache in NVFP4, the format the model was trained for (FlashInfer's writer with global scale 1: bf16 values, an
  E4M3 scale per 16, E2M1 codes; 144 bytes a cell and kv head instead of 1,024). Attention runs on the fp16 tensor
  cores: chunks of 32 cells are dequantized into shared memory (exact in fp16), queries and probabilities are split
  into fp16 high and low parts, and each (kv head, token group) splits its chunks over the same 40 blocks in every
  step, so a row's result never depends on the rows beside it (spec decoding and batching stay exact). NVFP4 K/V
  alone moves llama.cpp's own logits by KL 0.026 against its f16 cache (oracle/long.ids), which is what the engine's
  gate allows for. Past VRAM, each layer keeps a ring of the newest cells and reads older ones from pinned host memory.
- Prompt attention a row at a time (`Q4_ATTN_TOK`): past 2048 positions a 16-token window's union holds about four
  times the 513 groups any one of its tokens sees (2,161 on average over a 120K-token agent prompt), and the window
  kernel multiplies every row against all of it. The per-row kernel first lists each row's own groups from the union
  (its picks in group order, then its own partial group), then one block per (row, kv head, split) runs the same
  dequantize and tensor-core steps over that list alone: the tile's 16 rows are the kv head's 8 query heads' high
  parts and then their low parts, so one MMA covers both and the two halves are added. A row's chunks then depend on
  its own picks only. With the window kernel, past 2048 positions a chunk also holds other rows' picks, which moves a
  row's rounding with the rows beside it: drafted greedy decoding then differs from a token at a time (q4capi at 5,000
  tokens) and two sessions decoded together differ from each alone (q4capi on oracle/long.ids). `Q4_ATTN_TOK=2` runs
  decode steps the per-row way as well, which makes both the same again; `Q4_ATTN_TOK=1` prompts only. On a 4070 Ti a
  120K-token agent prompt reads in 39.1 s instead of 45.4 (attention 11.7% of the GPU time instead of about a third);
  a 16-row window over 65K cells takes 97 us instead of 419, a single row the same 20 us. Rows share most of their
  picks, so cells in host memory (past a session's VRAM ring) are first copied once for the window, the union's
  pools to a VRAM stage, and the rows read them from there: with a 4096-cell ring a 16-row window over 65K cells
  takes 1.39 ms instead of 1.98 (the window kernel 3.07), and decode on a short session with most of its cells in host
  memory runs about 3% faster.
- Head: Q6_K GEMV over 248,320 rows for T tokens, fused argmax / sampling.
- Experts in host memory, decode (`Q4_CPU_EXPERTS`): a step's host pass runs on CPU threads that read the tiled bytes
  from pinned RAM (about 50 GB/s against PCIe's 20) while the GPU runs the VRAM pass. The CPU repeats the int8 kernel's
  sums exactly: the same integer dots per 32-block (AVX-VNNI, the unsigned operand offset by 128 and corrected), the same
  fused multiply-adds in the same order and warp split, so a row's result does not depend on where its expert ran. The
  GPU hands a pass over through pinned memory: an export kernel (only the window's tokens' activations: a quarter of the
  fragments at 4 tokens) and a sequence number the CPU watches, then a kernel that waits for the CPU's done number
  (system-scope loads) before taking the outputs back; SiLU and the activations' quantization stay on the GPU.
- Prompts: chunks of one session a layer at a time, 512 tokens or a tail of 128 to 448 (a multiple of 64; a chunk
  reads most experts whatever its size, so shorter tails go in 16-token steps). With experts in host memory, prompt
  groups of up to `Q4_PREFILL_CHUNKS` chunks go a layer at a time together, each layer's host experts copied to VRAM
  once for the group, so a group's last chunk can be any multiple of 16; a checkpoint can be taken inside a group (the
  chunk holding it split there, each layer's recurrent state copied out after that chunk). A group's MoE runs over up
  to four adjacent chunks at a time (their rows follow each other), so each expert's weights are read once for them
  instead of once a chunk: on a 4070 Ti a 120K-token prompt reads in 35.7 s instead of 39.1 and an 11.5K-token one in
  3.31 s instead of 3.63. Its scratch past the first chunk is lent to experts between groups like the group's buffers
  (the two-level int8 experts were tried for these runs too: their per-32-block rescaling makes them 17% slower). The projections and
  experts run on the fp16 tensor cores:
  weights dequantized to fp16 in registers, activations fp16, fp32 accumulation over all of K (the two-level int8
  path's per-32-block rescaling bound it), so the chunk equals 16-token steps up to rounding, held to KL against them
  and to the recall and refusal checks. The projections are a tiled GEMM (8 warps of weight tiles by 8 windows, the
  windows' activations staged in shared memory); each (token, expert) pair lands in a slot of up to 16 tokens of one
  expert, and a cluster of four blocks per slot streams that expert's gate/up and down, the SwiGLU quarters swapped
  through distributed shared memory. The mixes run over the whole chunk with the decode arithmetic (a block per
  weight unit and four 16-token groups); the GDN conv and recurrence go token by token; routing is one router pass;
  PLE and the QSA kernels run a 16-token window at a time.
  Goal 10,000 tok/s sustained cold.

## Verification

The oracle is llama.cpp (qwen4exp) on the same GGUF: `oracle/q4oracle` dumps per-layer residuals, routing and logits
for a prompt. Every kernel is checked against our double / fp32 reference on real weights (`q4mmv`, `q4bf16`, `q4hc`,
`q4moe`, `q4df2`, `q4draft`); the reference and the fast engine against the oracle (argmax agreement and KL,
`q4check`, `q4engine`). Speculative decoding must give exactly the tokens of plain greedy decoding (`q4spec`), since
every kernel computes a token's rows independently of the window around it. Before the engine serves: recall at
135k / 259k and refusal checks.

## Milestones

1. Loader: mmap the GGUF, tensors to VRAM, layout table. Reference ops in plain CUDA (correct, not fast), layer-by-layer
   match against Strata dumps.
2. Full decode of one token, then a T-token verify window, greedy text equal to Strata.
3. Persistent per-layer kernels; measure bytes/time per phase against the 862 GB/s line.
4. Drafter (DFlash2) on the same path.
5. Rust shell: API (OpenAI + Anthropic), caching, prefill, long-context K/V; then it becomes the serving default if it wins.
