# qwen4-engine

A decode engine for local models on an RTX 5090 Laptop GPU, on our own kernels.

Current focus: Mistral 5 Nano (an uncensored checkpoint, read straight from its safetensors; `core/src/m5/`, #245), one
session served to Claude Code through `q4serve`. Goals: the best quality possible, 200 tok/s decode in real interactive
agent sessions, 10,000 tok/s prompt reading with exact prompt math, and a 1M window whose cache grows as it is used. Its
routed experts live in VRAM, pinned RAM and the checkpoint; the BF16 projections are stored in 12.5 bits a weight and
decoded exactly.

Paused, its caching work kept: Qwen4-35B-A3B (an uncensored fine-tune, IQ4_NL or IQ4_XS GGUF), one session or up to four
batched in each step. Its decode path streams each layer's weights at close to full memory speed on the int8 tensor
cores. Its goals: about 600 tok/s on code in one session with a 1M window, 1000 tok/s in all across four sessions of
262k, 20,000 tok/s sustained cold prompt reading, with quality judged by how well it does on the hard benchmark
(`bench/`), and its caching first: a conversation, a restart or a new conversation that starts like an earlier one is
not read again.

Qwen4 status: the whole forward pass and the DFlash2 drafter run on our own kernels and match the reference, past 2,051
tokens too (QSA block selection). K/V is NVFP4 and the indexer keys E4M3 (the trained formats); about 650k cells fit
in VRAM beside the weights, and longer windows keep the newest cells in a VRAM ring and read the rest from pinned host
memory (`vram_cells`). Prompts are read in chunks of up to 512 tokens (a tail of 128 or more as one shorter chunk) a
layer at a time, each weight read once per chunk, the projections and experts on the fp16 tensor cores (equal to
16-token steps up to rounding).
[DESIGN.md](DESIGN.md) has the model math, the per-step byte budget and the milestones; [AGENTS.md](AGENTS.md) the
rules for working here.

- `core/`: CUDA C++ (sm_120; other GPUs by `CMAKE_CUDA_ARCHITECTURES`, such as 89): GGUF reader, reference path, kernels, tests and benchmarks. `core/include/q4.h` is the C
  interface: sessions read tokens and decode in drafted rounds that sample exactly from the target, with checkpoints.
- `oracle/`: reference dumps from llama.cpp, used only to check results.
- `train/`: fine-tuning of the DFlash2 drafter on the target's own continuations (PyTorch), from task prompts, from
  agent sessions shaped like a captured Claude Code request, and from real agent transcripts cut where the model speaks.
- `crates/tokenizer`: the tokenizer and chat template in Rust, equal to llama.cpp's ids and the GGUF's template.
- `crates/server` (`q4serve`): the Anthropic Messages API (streaming, thinking, tool use) for Claude Code, four
  sessions batched, each request on the session that saves the most reading (a checkpoint furthest into its prompt,
  else the fewest cached tokens written over that are likely asked for again: a conversation whose last reply called
  a tool or was cut off is kept over one that ended its turn, and a client's summary of its conversation or its next
  conversation, by the API's `metadata.user_id`, takes that client's session; side requests never take a
  conversation's session while another is free; a new conversation with the same tools and system prompt starts from
  another session's state, read once, through checkpoints where a prompt's second and third messages start; a reply's
  end token is not read, so the checkpoint after a reply is where the next turn goes on). `Q4_MODEL`, `Q4_DF2` and
  `Q4_DF2_VOCAB` name the files (without the last two, drafts are copies from the session's context only); `Q4_PORT` (8092), `Q4_HOST` (127.0.0.1; 0.0.0.0
  listens on every interface), `Q4_SESSIONS` (4), `Q4_CTX` (cells a session, 262144), `Q4_AUX_CTX` and
  `Q4_AUX_VRAM_CELLS` (short sessions after the first, for side requests: their cells and the most of them in VRAM),
  `Q4_TOTAL_CTX` (above 0: sessions sized as they are used, sharing that many cells, each up to `Q4_CTX`, and no more
  than leaves `Q4_RAM_FREE_GB` GiB of the system's RAM available, 4; `Q4_DECODE_SHARE`, the GPU time sessions writing a
  reply get while another reads a prompt, 0.5; the VRAM
  goes to the sessions used in the last `Q4_HOT_S` seconds, 60; a conversation of 8192 tokens or more is parked to a
  file in `Q4_PARK` (default `$XDG_CACHE_HOME/q4serve/park`, up to `Q4_PARK_GB`, 16, 0 turns it off, leaving
  `Q4_PARK_FREE_GB`, 20, of its disk free) when its session goes to another or the server stops, and read back, not read again, when a prompt goes on from it (the file stays until a later one of the same
  conversation replaces it); a
  prompt past its fair share while the others hold
  theirs gets the API's prompt-too-long error, so the client compacts), `Q4_VRAM_CELLS` and `Q4_VRAM_FREE_MIB` (VRAM
  left free once loaded, 500: fewer VRAM cells if needed), `Q4_STAGE_CACHE` (host K/V pools each session keeps in VRAM
  per attention layer for the next step, a power of 2, about 2.3 KB a pool; 0, the default, none), on a card that cannot hold every expert `Q4_EXPERT_VRAM_MIB` (MiB of experts in
  VRAM, the rest in host memory; 0, the default, all in VRAM), `Q4_EXPERT_PROFILE`, `Q4_EXPERT_ADAPT` (1: they follow use),
  `Q4_CPU_EXPERTS` (threads) and `Q4_PREFILL_CHUNKS` (DESIGN.md, smaller cards), `Q4_ATTN_TOK` (1: decoding attends row by row, so that drafted and batched
  decoding equal a token at a time past 2,048 positions too) and `Q4_LOOP_GUARD` (1: sampled reasoning is kept from
  repeating itself or an earlier reply's reasoning, a stuck one ended, its filler words capped, and earlier replies'
  looped reasoning cut from the prompt: a sampling change off by default; DESIGN.md) set it up. `Q4_TOP_K` (20),
  `Q4_TOP_P` (0.95) and `Q4_MIN_P` (0) are the sampling of a request that does not say; `Q4_MODEL_NAME` is the name
  clients see. A tool a client defers (`defer_loading`) enters the prompt where the client's tool search names it.
  `q4serve render` prints the
  token ids of one request read on stdin. Its control panel is at
  `/` (and `/v1/status`): a live console (decode and prompt reading speed, how busy each expert is, VRAM, sessions,
  recent requests with counts only, totals with what counts against speed: reasoning loops ended, replies cut at
  max_tokens, prompts refused, tokens read again that a cache held, conversations parked to make room for another; the
  log) and a chat
  whose conversations are saved in `Q4_CHATS` (default `$XDG_DATA_HOME/q4serve/chats`); other clients' requests stay
  in memory. `crates/q4sys` binds the C interface.
- `crates/checks`: `q4quality PORT CONTEXT...` (recall of three facts deep in long contexts, and refusal checks,
  against a running `q4serve` before it serves by default), `q4servecheck Q4SERVE` (the server end to end) and
  `q4kl A.f32 B.f32 [V]` (two logits files compared).
- `tools/check.sh`: the full local check; needs `Q4_MODEL` (the GGUF), `Q4_DF2` (the drafter pack), `Q4_DF2_VOCAB`
  (the drafter head's token ids), the oracle dumps (`Q4_ORACLE_DIR` and `Q4_ORACLE_LONG`, made by `oracle/run.sh`) and
  a python with PyTorch (`Q4_TRAIN_PYTHON`).

MIT License, see [LICENSE](LICENSE).

More projects: [milescoviello.com](https://milescoviello.com)
