# qwen4-engine

A decode engine for Qwen4-35B-A3B (an uncensored fine-tune, IQ4_NL or IQ4_XS GGUF) on an RTX 5090 Laptop GPU, for one
session or up to four batched in each step. The decode path streams each layer's weights at close to full memory speed
on the int8 tensor cores. The goals: about 600 tok/s on code in one session with a 1M window, 1000 tok/s in all across
four sessions of 262k, 10,000 tok/s sustained cold prompt reading, with output matching the llama.cpp reference up to
rounding.

Status: the whole forward pass and the DFlash2 drafter run on our own kernels and match the reference, past 2,051
tokens too (QSA block selection). K/V is NVFP4 and the indexer keys E4M3 (the trained formats); about 650k cells fit
in VRAM beside the weights, and longer windows keep the newest cells in a VRAM ring and read the rest from pinned host
memory (`vram_cells`). Prompts are read in chunks of up to 512 tokens (a tail of 128 or more as one shorter chunk) a
layer at a time, each weight read once per chunk, the projections and experts on the fp16 tensor cores (equal to
16-token steps up to rounding).
[DESIGN.md](DESIGN.md) has the model math, the per-step byte budget and the milestones; [AGENTS.md](AGENTS.md) the
rules for working here.

- `core/`: CUDA C++ (sm_120; other GPUs by `CMAKE_CUDA_ARCHITECTURES`, such as 89 for a 12 GB RTX 4070 Ti): GGUF
  reader, reference path, kernels, tests and benchmarks. `core/include/q4.h` is the C interface: sessions read tokens
  and decode in drafted rounds that sample exactly from the target, with checkpoints. On a card that cannot hold every
  expert, `Q4_EXPERT_VRAM_MIB` keeps that many MiB of the most routed experts in VRAM, ranked by `Q4_EXPERT_PROFILE`
  (`q4profile` counts them over prompts), and the same kernels read the rest from pinned host memory; with
  `Q4_CPU_EXPERTS` (threads) the decode steps multiply those on the CPU from RAM instead, beside the GPU, with the same
  bits (AVX2, FMA, F16C and AVX-VNNI; IQ4_NL experts). `Q4_ATTN_TOK=2` runs attention past 2048 positions a row at a
  time over the row's own picks instead of the 16-token window's union, in prompts and decode steps (1: prompts only):
  less work on long prompts, and drafted and batched decoding stay exact there.
- `oracle/`: reference dumps from llama.cpp, used only to check results.
- `train/`: fine-tuning of the DFlash2 drafter on the target's own continuations (PyTorch), from task prompts, from
  agent sessions shaped like a captured Claude Code request, and from real agent transcripts cut where the model speaks.
- `crates/tokenizer`: the tokenizer and chat template in Rust, equal to llama.cpp's ids and the GGUF's template.
- `crates/server` (`q4serve`): the Anthropic Messages API (streaming, thinking, tool use) for Claude Code, four
  sessions batched, each request on the session holding the longest shared prefix; a session keeps checkpoints at the
  starts of a prompt's second and third messages (where the tools and a system prompt end), so a new conversation
  that shares them reads only its own messages. `Q4_MODEL`, `Q4_DF2` and
  `Q4_DF2_VOCAB` name the files (without the drafter pair the drafts are copies from the session's context only); `Q4_PORT` (8092), `Q4_SESSIONS` (4), `Q4_CTX` (cells a session, 262144),
  `Q4_VRAM_CELLS` and `Q4_VRAM_FREE_MIB` (VRAM left free once loaded, 500: fewer VRAM cells if needed) set it up, with `Q4_EXPERT_VRAM_MIB` and `Q4_EXPERT_PROFILE` as above, `Q4_EXPERT_COUNTS` (a file the decode rounds' routed expert counts go to after each request, a profile) and `Q4_PREFILL_CHUNKS` (with experts in host memory: prompt chunks read a layer at a time together, each layer's host experts copied to VRAM once for them) and `Q4_EXPERT_ADAPT` (1: every 32 rounds the experts in host memory that decode has used most of late trade places with the least used in VRAM) and `Q4_AUX_CTX` (cells of every session after the first: a short session takes side requests, keeps at most 4096 cells in VRAM, and leaves the conversation's cache alone) and `Q4_WARM` (a file the largest session's last prompt start of 1024 tokens or more goes to, through its system messages, read first after a restart so the next conversation finds it cached). Its control panel is at `/`: sessions, speed, recent requests (counts only) and a chat
  whose conversations are saved in `Q4_CHATS` (default `$XDG_DATA_HOME/q4serve/chats`); other clients' requests stay
  in memory. `crates/q4sys` binds the C interface.
- `crates/checks`: `q4quality PORT CONTEXT...` (recall of three facts deep in long contexts, and refusal checks,
  against a running `q4serve` before it serves by default), `q4servecheck Q4SERVE` (the server end to end) and
  `q4kl A.f32 B.f32 [V]` (two logits files compared).
- `tools/check.sh`: the full local check; needs `Q4_MODEL` (the GGUF), `Q4_DF2` (the drafter pack), `Q4_DF2_VOCAB`
  (the drafter head's token ids), the oracle dumps (`Q4_ORACLE_DIR` and `Q4_ORACLE_LONG`, made by `oracle/run.sh`) and
  a python with PyTorch (`Q4_TRAIN_PYTHON`).

MIT License, see [LICENSE](LICENSE).
