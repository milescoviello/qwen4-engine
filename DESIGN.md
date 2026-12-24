# qwen4-engine: design

A decode engine for one model on one GPU: Qwen4-35B-A3B (an uncensored fine-tune, IQ4_NL or IQ4_XS GGUF) on the RTX 5090
Laptop GPU (sm_120, 82 SMs, 24 GB). Goals: about 600 tok/s on code in one session with a 1M window, and 1000 tok/s in
all for four sessions of 262k, with quality judged by how well it does on the hard benchmark (bench/BENCH.md).

## Requirements

- Speed: judged on both a short code prompt (greedy, ~1,000 tokens) and real agent sessions (sampling, real session
  contexts); neither may regress against Strata, and prefill may not either.
- Context: 1M tokens (K/V that does not fit VRAM beside the weights streams from pinned RAM).
- RAM: at most 12 GB of system RAM for the engine, pinned K/V copies included. The PLE table is not read in ahead:
  its rows come from the file as steps ask for them, all of a step's rows at once (io_uring: those not in the page
  cache load together, about 0.8 ms for 64 cold rows against 2.7 ms faulting them in; a round's first token's rows
  and a copy's are requested before the drafter runs), and stay only as long as the page cache keeps them.
- Up to four sessions batched in one step: every row-wise kernel reads the weights once for all of them; the
  recurrent states, K/V, selection and drafter ring are per session, located through the step's row table. One drafter
  pass drafts every session's block (up to 32 rows) the same way.
- Drafter: any precision, tuning or retraining; it never changes the output.
- Server in Rust: Anthropic Messages and OpenAI chat completions, streaming, tool calls, thinking on/off, caching.
- Weights: the 4-bit matrices IQ4_NL (an fp16 scale per 32 weights) or IQ4_XS (a 6-bit scale per 32 under an fp16
  one per 256), quantized with an imatrix from a Q8_0 or BF16 release; llama.cpp on the same file is the oracle.
- Images: the vision tower (mmproj BF16).
- Becomes the serving default only when it beats Strata on both benchmarks and passes KL, recall and refusal checks.

## Why a new engine

Strata and Basalt both sit near 340-360 tok/s on code on this GPU. Their decode step runs hundreds of separate kernels.
Profiles show long stretches with one small kernel on the GPU, memory reads far below peak, and gaps between launches. The
fix is a decode path built around persistent kernels that stream each layer's weights at close to full memory speed.
Retrofitting that into a general engine fought its structure (a Strata GDN megakernel came out slower).

## Languages

- GPU: CUDA C++ (sm_120), inline PTX where needed (mma, cp.async, e4m3/e2m1 converts, grid-wide sync).
- Smaller cards (measured on a 12 GB sm_89 RTX 4070 Ti): `Q4_EXPERT_VRAM_MIB` MiB of the routed experts stay in VRAM, the
  most routed first by a profile (`q4profile` writes one, `Q4_EXPERT_PROFILE` names it), the rest in pinned host memory,
  and the matmuls take each expert at its own address. A card that holds every expert runs the same kernels as before.
  - Decoding: the host experts run beside the VRAM pass, on the GPU over the bus (64 warps: more crowd PCIe) or, with
    `Q4_CPU_EXPERTS` threads, on the CPU from RAM (about 50 GB/s against PCIe's 20). The CPU repeats the int8 kernel's
    sums exactly (the same integer dots by AVX-VNNI, the same fused multiply-adds in the same order and warp split), so a
    row's result does not depend on where its expert ran; the passes are handed over through pinned memory by sequence
    numbers.
  - `Q4_EXPERT_ADAPT=1`: experts that decoding used clearly more of late (a decaying count, margins past the counting
    noise) trade places with ones in VRAM, and the VRAM only prompt groups use holds copies of the next best between them.
  - Prompts: groups of up to `Q4_PREFILL_CHUNKS` chunks go a layer at a time together, each layer's host experts copied
    to VRAM once for the group and each expert's weights read once for up to four adjacent chunks: the same bits as the
    chunks one by one (`q4group`).
  - Below sm_90 there are no thread-block clusters: a prompt chunk's experts run as two launches. The mix's projection
    loops over its tiles on a GPU that runs fewer than 64 of its blocks at once.
- Host: Rust (server, tokenizer, chat template, scheduling, caching), calling the CUDA C++ core through a C ABI.

## Model math per decode token

State per token: a residual of hc_count = 4 streams x 2048 (8192 floats).

Per layer (40 layers: 30 GDN "linear_attention", 10 QSA "full_attention" at every 4th layer, indices 3, 7, ..., 39):

1. PLE (layer 1 only, `ple_layer_ids = [2]`): hashed 2- and 3-gram ids (16 heads, primes ~10M each) -> rows of
   128 values from the 160M-row table (Q5_0, Q8_0 or BF16: 13.1, 20.3 or 38.1 GiB, read from the file through the page
   cache; the host copies a step's rows as stored, the GPU converts them) -> key (8192) and value (2048) projections ->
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
drafter's greedy walk, which the draws do not touch, so the drafts left are still draws from q. With the server's loop
guard on (`Q4_LOOP_GUARD=1`; off by default, since it changes the sampling), while a sampled reply reasons (until
`</think>`), p is under it: the logit of a token that would make the reasoning's end repeat a stretch of an earlier
reply's reasoning in the context (an agent that copies its last turn's reasoning runs the same command over and over),
or go on round a stretch the reply has said twice in a row and 12 tokens of a third time (a cycle, or a run of one
token), 12 tokens or longer, drops by 0.8 1.75^(len - 12) before the top-k and top-p cut (DRY-style; a loop the model is
sure of would leave no other token after the cut; the answer and tool calls are not guarded, since they must repeat text
verbatim). A stretch said once more passes: sound reasoning restates the lines, numbers and code it checks (a third of
real agent reasoning blocks repeat a 12-token stretch; on the hard benchmark the guard that held every such repeat back
solved 28 of 52 against 36 without the guard, and no reply there goes round a stretch a third time; in real agent
sessions that marks about 1% of reasoning blocks, the filler spirals among them). A reasoning stuck rephrasing a few
words (its last 256 tokens fewer than 40 distinct, at least half of them ending a 4-token phrase said earlier in those
256, and at least a quarter of them in sentences or lines said whole earlier in those 256, 64 tokens before too: an
agent narrating a tool call it never makes, saying the same short sentences again and again; working with numbers and
writing code also use few distinct tokens and repeat short phrases, but their lines change, a table's counter or a
carry's limb) ends there (p is `</think>` alone; the server's log marks such a request), and an earlier reply's
reasoning goes into the prompt only up to where it went round such a loop (a loop left in the context primes more: in
real agent sessions 0.3% of reasoning blocks loop with no loop earlier in the conversation, 14% after one, 40% or more
after two); a filler word is capped too: once the reply's last 64 reasoning tokens hold four of the vocabulary's "hmm"
tokens, they are no candidates (filler spirals, "Hmm — hmm, hmm.", grow the same way: about 0.5% of reasoning words at a
conversation's start, 15 to 30% late in the ones that spiral; sound reasoning holds at most three in 64 tokens, and a
cap at two cost answers); drafts are checked against that p, so the output still follows it exactly. Drafter weights never
change the output (every token is checked by the target), so the drafter may be stored in any precision: a pack's
matrices are each Q8_0 or IQ4_NL (`train/pack_iq4nl.py`; the MLP's alone in IQ4_NL keeps the drafts kept as often and
reads a third fewer bytes). It was trained against the base model; `train/` fine-tunes it on this target's own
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
  ordered reduction with silu, then the up projection with the stream mix as its epilogue. While it waits on its barriers
  (DRAM idle), it brings the first 4 MB of the next op's weights into L2 (the q/k/v/z projection, the router, the head).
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
  step, so a row's result never depends on the rows beside it (spec decoding and batching stay exact). A prompt
  chunk's windows go a row at a time instead, each row over its own picks only, with fp16 queries and probabilities
  (rounding-level): deep in a context a window's 16 rows pick nearly disjoint groups, so its union is up to 16 times
  a row's and the union attention computes mostly on cells a row cannot see. NVFP4 K/V
  alone moves llama.cpp's own logits by KL 0.026 against its f16 cache (oracle/long.ids), which is what the engine's
  gate allows for. Past VRAM, each layer keeps a ring of the newest cells and reads older ones from pinned host memory:
  before a step's attention, the union pools only host memory holds are gathered into a VRAM stage with many loads in
  flight (PCIe at about 51 GB/s; the attention's own chunked loads got about 12).
  Resizable sessions share one budget of cells: each open session's scratch, pooled keys and ring sit in one VRAM
  allocation that is placed again between rounds when sizes change (pooled keys copied through host memory, rings
  refilled from the host copies), the VRAM cells going to the sessions in use. A closed session holds no VRAM: its
  recurrent states and drafter ring are allocated when it opens. A session whose conversation is about to be written
  over is parked to a file (its checkpoints' states, the QSA layers' K/V cells and pooled keys, its tokens; written
  whole, then marked done), so a prompt that goes on from it is read back at disk speed rather than read again; read
  back, its checkpoints are the session's again (the marks too), so a later prompt that parts from it early still
  starts near. A file read back stays: a new conversation with the same system prompt starts from its mark without
  taking it from its own conversation; a later file of that conversation (its tokens and checkpoints a superset)
  replaces it.
- Head: Q6_K GEMV over 248,320 rows for T tokens, fused argmax / sampling.
- Prompts: chunks of one session a layer at a time, 512 tokens or a tail of 128 to 448 (a multiple of 64; a chunk
  reads most experts whatever its size, so shorter tails go in 16-token steps). The projections and experts run on
  the fp16 tensor cores:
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

Quality is judged by the hard benchmark; the checks below are engineering checks of the kernels and paths. The oracle
is llama.cpp (qwen4exp) on the same GGUF: `oracle/q4oracle` dumps per-layer residuals, routing and logits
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
