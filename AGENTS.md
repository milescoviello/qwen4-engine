# AGENTS.md

**Reread, in full and often, this whole file and every rule the owner has told you to keep in your memory: work from the
rules as written, never from what you remember of them, and never drop one.** Write everything (code, comments, docs,
commits, issues, PRs) as if it is public: no personal names, home paths, private hosts, tokens or local setup details.
Paths and machine settings come from environment variables or arguments.

Decode engine for local models on the RTX 5090 Laptop GPU (sm_120, 24 GB, 862 GB/s measured). Current focus: Mistral
5 Nano (an uncensored checkpoint, safetensors; `core/src/m5/`, #245) served to Claude Code, faster and on fewer
resources, 8-bit weights where they keep the most quality. The Qwen4-35B-A3B engine (an uncensored fine-tune, IQ4_NL or
IQ4_XS GGUF, up to four sessions a step) is paused, its caching work kept; its goals stay below. Its plan and byte
budget: [DESIGN.md](DESIGN.md).

## The owner's requirements (hard rules)

These come from the owner and override any other rule or measurement here. A change that breaks one is not merged.

- Mistral 5 Nano (current focus): the best quality possible; 200 tok/s decode, counted as tokens a second in real
  interactive agent sessions (drafted tokens included); 10,000 tok/s prompt reading; one session, a 1M window whose
  cache grows as it is used (taking room from the expert cache). Activations may be 8-bit (int8 with a scale per 32:
  the prompt matmuls with `M5_INT8`, the CPU experts' latents). 8-bit weights serve where they keep the most quality: a BF16 matrix serves as int8 with
  a scale per 32 (the scale with the least error) when its KL against the exact build stays at the run-to-run noise
  floor (the output head), else only with no hard-benchmark loss; the rest stay at their shipped precision or a lossless
  form of it (the 12.5-bit format); the routed experts stay as shipped (MXFP4). MTP drafting, which keeps the model's
  own distribution, is not held behind the hard benchmark: the fastest measured number of drafts serves.
- Every model serves its full 1M-token window: past what VRAM holds, the cache lives in pinned RAM; the window is never
  shrunk to fit.
- Speed goals are averages over real use: output tokens over decoding seconds and new prompt tokens over reading
  seconds, across a whole agent session or benchmark run; a best single request is never the measure.
- Every served model sees the images a client sends: its vision encoder loads only when a request carries an image and
  is freed afterwards, so it costs nothing otherwise.
- Muse Glimmer 1.5 30B (dense, an uncensored checkpoint; Q5_K_L, the highest quant, in this engine): 300 tok/s decode and
  10,000 tok/s prompt reading.
- Real use is long interactive Claude Code sessions (many turns, tool calls, a growing context, compaction): real-use
  checks replay or drive those, not one-shot prompts.
- Qwen4 (paused): 600 tok/s in one session with a 1M window, at full quality and deep context; 1000 tok/s in all
  for four sessions of at least 262k each; 20,000 tok/s cold prompt reading.
- Performance is useful work per second. A reply that loops, runs on to max_tokens, or makes the engine read a
  conversation again counts against speed; a change that is faster but loops more or answers worse is not faster.
  Speed reports include the loop rate, the replies cut at max_tokens and the time spent reading context again.
- Quality is never traded for speed, and nothing slower is merged, unless it does better on the hard benchmark: a
  change that gains items beyond chance is wanted even if it is slower.
- Quality is judged by how well the engine does on the benchmark (the hard benchmark, [bench/BENCH.md](bench/BENCH.md)),
  not by matching another implementation's numbers: the engine is our own design, not a clone.
- The PLE table is served at full precision (BF16, as the base model ships it).
- What the owner asks to be installed, kept or used stays in service. A measurement that disagrees goes to the owner;
  it does not remove it.
- A conversation is read once. Interrupts, restarts (parking), compactions and a client's edits to earlier messages
  must not make the engine read it again; a reply after an interrupt starts at once.
- Sessions share the context budget so that each gets as much as it can; a new session must not cut the context of
  the ones already running.
- RAM: the system always keeps at least 4 GB available; the engine uses the rest to be faster or smarter (the shared
  budget grows only while that holds: `Q4_RAM_FREE_GB`).
- Reasoning does not loop: no repeated stretches, no filler spirals, no running the same command over and over.
- Everything that runs on the engine (the server, a test server, `m5run` and the other tools, profiles, KL or quality
  runs, benchmarks) shows live in the console, the expert heatmap and all: the engine publishes its state whatever
  program drives it (`Q4_LIVE_DIR`), and nothing runs that the console does not show.

## From a change to service

The owner's process. Every report leads with the hard benchmark, the main benchmark.

- **Pull request:** CI passes.
- **Merge into main:** `tools/check.sh` passes, and so does the speed test of the engine the change touches, main and
  the change in the same run, unless the change gains hard-benchmark items beyond chance against main:
  - Mistral 5 Nano (`core/src/m5/`), the server or the tokenizer: a recorded agent session replayed on both builds as
    served, in pairs that take turns going first, at temperature 0 so that both write the same text; on average neither
    decoding nor prompt reading more than 2% below main.
  - Qwen4's engine: `tools/speed.sh MAIN_TREE CHANGE_TREE` shows no replay (one session, four sessions, four sessions at
    250k, cold prompt reading) more than 1% below main.
- **Release** (a main commit into service): `tools/release.sh INSTALLED_DIR TOTAL` against the installed build, both
  served as they are used (four sessions sharing TOTAL cells, the loop guard on). Each of these blocks it:
  - the hard benchmark, one seed: its gates ([bench/BENCH.md](bench/BENCH.md)) against the installed build's run;
  - real Claude Code (`bench/gate.py`): four agents at once on tasks long enough that they compact, and one agent
    with a 1M window. Every agent finishes, the client's own compaction and `/compact` both work, and the agent
    answers from the compacted session;
  - tokens read again: none, or fewer than the installed build's (what is left has an open issue);
  - sessions parked by the installed build resume in the new one without being read again;
  - the system's available RAM never under 4 GB during the runs.
- **Install:** a release that passes is installed at once, whatever is running: `tools/install.sh DEST RESULTS`, then
  the server restarted. The server parks its sessions when it is stopped, and the restart waits until it has exited.
  The earlier build is kept beside it for rollback.

## Layout

- `core/`: CUDA C++ kernels, GGUF reader, the fp32 reference path; `core/include/q4.h` the C interface (`libq4`).
  CMake + Ninja, sm_120 (other GPUs by `CMAKE_CUDA_ARCHITECTURES`; sm_120 code must not get slower for them). A card that
  cannot hold every Qwen4 expert (12 GB) keeps the most used in VRAM (`Q4_EXPERT_VRAM_MIB`; DESIGN.md, smaller cards).
- `oracle/`: llama.cpp reference dumps (`q4oracle`, built against a llama.cpp with qwen4exp support: `LLAMA_CPP_DIR`);
  `m5ref.py`, the exact NumPy reference of Mistral 5 Nano.
- `core/src/m5/`: Mistral 5 Nano (#245) from its safetensors checkpoint: `m5run` runs it, `m5test` holds its kernels to
  a CPU reference and its expert store's copies to the checkpoint (`M5_MODEL` in `tools/check.sh`), `m5bench` reports their speed; `capi.cpp` its `q4.h` as `core/build/m5/libq4.so`, which `q4serve`
  serves when built with `Q4_LIB_DIR` there and `Q4_MODEL` set to the checkpoint directory (one session, parked to a
  file and back like the Qwen engine's, `park.cpp` and `m5park`; a prompt fed a forward span a call, `q4_prompt_chunk`).
  Its attention caches grow with the conversation, 65,536 positions at a time, into address ranges reserved for the
  whole window (`vmem.hpp`), the VRAM taken from the resident experts and given back after five idle minutes (`m5kv`); a prompt span's workspaces (`M5_SPAN` tokens, 8192) are mapped the same way only while a prompt reads. `M5_SMALL_PROMPT=N` reads a prompt of up to N tokens in decode-sized steps instead (its experts taken as decoding takes them: the resident set and the lent bank stay as they are). A prompt's reads take cold RAM slots; `M5_PROMPT_RAM=N` lets at most N be cold at a time (0: no limit, every read takes the least used slot): below it a prompt's read takes a warm slot (the least used), at it, and for decoding's own reads once no RAM slot is free, the cold slot whose expert a prompt routed least recently goes (the reply goes on from the prompt's last tokens, and a span reads layer by layer, so the newest or oldest read would be an expert those tokens use), so prompts do not push out the experts decoding keeps in RAM. `M5_SPAN_CPU=N` has a span of up to 2,048 tokens compute each expert outside VRAM that has at most N of its tokens on the CPU from RAM instead of uploading it (an upload moves the whole expert for those few tokens); the CPU starts while the GPU runs the block's mixer. A span takes back only the lent bank slots it uploads into; the others keep their experts for decoding.
  Its routed experts live in three tiers (`store.hpp`; each holds an expert's down projection by 32-column groups, so
  the kernels and the CPU read only the hidden columns its squared ReLU left nonzero): VRAM, pinned RAM (as much as leaves `M5_RAM_KEEP_MIB`
  available, 4096 by default, never under 3 x 512 slots: given back within a second when available RAM falls under it or
  the system stalls on memory (`/proc/pressure/memory` some avg10 at 10% or more), grown back a GiB every 10 s while
  neither holds, and at start it stops growing past 3 x 512 slots while the system stalls; its pages are 2 MiB only as
  far as the free 2 MiB blocks go, 256 of them left for the desktop (an iGPU driver restores desktop buffers with 2 MiB
  allocations and reclaims in a loop without them), so filling it never reclaims other programs' memory for huge pages;
  the tests' engines (`m5kv`, `m5park`, `m5span`, `m5draft`) cap it at 8 GiB (`Options::ram_max_mib`) so a check
  run leaves the desktop's page cache alone; copies of experts in VRAM give way first, `M5_RAM_COPIES=1` keeps them) and the
  checkpoint (16 reader threads; a decoding step's reads in eight parallel pieces); a decoding step's experts that are not in VRAM run on the CPU
  (`cpuexp.hpp`, AVX-VNNI with int8 latents, an expert's tokens of a step together, `M5_CPU_THREADS` threads, 12 by default, idle ones waiting in umwait's light sleep: WAITPKG); `M5_EXPERTS` names the expert file `m5repack` writes (every expert's blob aligned, its down projection grouped:
  reads take it as it is) to read them from instead of the checkpoint; `M5_HITS` names the file of hit counts that places them at
  start, and a decaying count of the session's own routes moves them after; `M5_PROFILE=1` reports where each prompt read's and decoding's time went, and how the experts decoding read again from disk had left RAM (a prompt's cold slot recycled, taken by a prompt, taken by decoding, given back); `M5_ROUTE_TRACE=FILE` writes each MoE block's routes as the engine meets them, for placement studies offline (per block: five int32, kind 0 a decoding step or 1 a prompt span, the block, its tokens, the resident and RAM slots then, and 10 int16 expert ids a token). Its BF16 projections are kept in 12.5 bits a weight
  and decoded exactly (`c12.cuh`; `m5run --no-c12` keeps BF16); `M5_Q8` (`m5run --q8`) a mask of those served as int8
  (1 the GDP q k v gate, 2 the GDP out, 4 the output head, 8 / 16 / 32 / 64 a GDP part alone). Its MTP block drafts
  tokens (`mtp.cu`): `M5_DRAFT=N`
  makes N drafts a decoding round, verified in one pass and each kept with the model's own probability (off by
  default; a draft step leaves out the experts still on their way from disk, whose reads go on for later steps); `m5draft` holds drafted greedy decoding to plain greedy decoding (also on one graph with the drafts on the 8-bit head), and with `M5_EXPERTS` set an engine without the MTP block (`M5_DRAFT=0`) reading the expert file to one reading the checkpoint. `m5span` holds a span read with `M5_SPAN_CPU` to the same span on the GPU alone. `M5_DRAFT_SAMPLE=1` draws each draft from the MTP head's own distribution (its top 32 at the
  request's temperature and filters) and keeps it with min(1, p/q), the rest of p drawn in its place, instead of drafting
  its argmax. `M5_DRAFT_CARD=1` drafts with the MTP
  experts the card holds only (the others promoted for later rounds); `M5_MTP_FILE` (`m5run --mtp-file`) puts tuned
  MTP tensors in place of the checkpoint's (`train/m5mtp.py`); `M5_DRAFT_VOCAB=FILE` (`m5run --draft-vocab`) has a
  one-graph draft's head read only the rows of the file's first `M5_DRAFT_VOCAB_N` tokens (16384; the model's most
  frequent picks, `train/m5vocab.py`) and of the tokens the conversation holds. A draft reads the served head when it is int8 (`M5_Q8` bit 4), else a 4-bit copy, so the int8 head costs no second copy's VRAM. `M5_ONE_GRAPH=1` (`m5run --one-graph`, as served) runs
  a decoding step as one graph: each MoE block's routes and latents reach the host through pinned memory while the GPU
  goes on (its experts in VRAM beside the mixer), the host computes the CPU's pairs and answers the same way, and the
  step's promotions wait for its end, so a step reads only the expert slots whose uploads are done. `M5_PRIO=1` (`m5run --prio`)
  gives that step's mixer stream the card's highest priority and its side stream (the experts beside the mixer) the
  lowest, kept in the graph's nodes. `M5_GPU_RAM=PCT`
  (`m5run --gpu-ram PCT`) splits a one-graph step's misses: the GPU reads a block's single-token misses held in RAM in
  place over the bus while their estimated time (an expert at PCT percent of a CPU job's) stays under the CPU's.
  `M5_ROUGH_HEAD=1` (off by default) reads the output head of a drafted round in two stages (`rough.cu`, `pick.cu`): a
  2-bit copy (251 MB) scores every row on the int8 tensor cores, then the int8 head gives the logits of the rows within
  `M5_ROUGH_MARGIN` (4) of the 32nd best; a round with more than 4,096 such rows reads the whole head. `m5draft` holds
  its top 32 to the whole head's on a real prompt.
- `core/src/mg/`: Muse Glimmer 1.5 30B (dense, #382) from its GGUF (Q5_K / Q6_K blocks resident as shipped, the Q8_0
  head; the embedding in pinned host memory): `mgrun` runs it (`--logits`, `--gen`, `--bench`, `--act8` int8 prompt
  matmuls, `--drafter` its DFlash2 pack from `train/df2_pack.py`), `mgtest` holds its kernels to CPU math (`MG_MODEL` and `MG_DRAFTER` in `tools/check.sh`), `mgref` is
  its exact CPU reference; `capi.cpp` its `q4.h` as `core/build/mg/libq4.so` (one session; checkpoints keep the
  windowed blocks' newest 2,048 cells). Its 1M window: the global blocks keep the newest positions that fit in VRAM
  (`Q4_VRAM_FREE_MIB` left free) and every position in pinned RAM: a pass that reads keys older than the VRAM ring copies
  them to the card in pieces, each once a pass (prompt passes, and decoding windows past the ring, which then run
  outside the captured graphs). The DFlash2 drafter's kernels serve both models' geometries (`df2core.cuh`).
- `train/`: the drafter's fine-tuning in PyTorch (data from `core/build/q4taps`, the target's rows it borrows from
  `core/build/q4rows`); `train/check.py` holds it to the engine's drafter. Its prompts come from `crates/prompts`:
  `q4prompts` (tasks and files), `q4agentprompts` (agent sessions shaped like a captured request) and
  `q4sessionprompts` (real agent transcripts cut where the model speaks), the last two rendered by `q4serve render`.
  `train/m5mtp.py` tunes Mistral 5 Nano's MTP block toward the served model's sampling distribution (data from
  `core/build/m5taps` at the served precisions, `M5_Q8` / `M5_ACT8` / `M5_INT8`: tokens, final hidden rows, picks and
  the top 32 logits, which the trainer filters as the server samples; a shared system prompt read once and restored
  before each conversation, so the rows are those the served model sees after it), its FP8-served matrices rounded in the forward
  pass as the engine serves them, whole conversations held out (`--held-seq`, or every Kth with `--held-every K`) and scored by the share of drafts kept;
  `PREFIX.mask.npy` limits the loss to the positions it marks (the model's own replies); `--two W` adds the second
  draft's loss as served (its input the first step's output hidden and the model's own pick), and `--freeze-attn` keeps
  the attention projections as shipped (the indexer picks the keys they read), `--freeze-front` also the input linear and
  the norms before the attention.
- `bench/`: the hard benchmark ([bench/BENCH.md](bench/BENCH.md)): results, time and speed of the served model on
  generated math, code, long-context and agent tasks it cannot ace, with gates against a baseline run; `gate.py`, the
  release gate's real Claude Code runs.
- `crates/`: Rust. `tokenizer` (byte-level BPE from the GGUF and the chat template, tested against llama.cpp ids
  in `oracle/tok`; Mistral 5's Tekken and request layout, tested against mistral-common's ids in `oracle/tok-m5`),
  `q4sys` (the C interface; its `unsafe`), `server` (`q4serve`, tested end to end by `q4servecheck`), `checks`
  (`q4servecheck`, `q4quality`, `q4kl`), `dash` (`q4dash`, the always-on console: Basalt's web page from the
  `third_party/basalt` submodule, `Q4_BASALT_WEB`, fed from the engine's `/v1/status`, NVML and `/proc`; its model
  buttons run `Q4_DASH_CONTROL`; the older panel at `/classic`).

## Check before every push

`tools/check.sh` runs format, build with warnings as errors, the kernel tests against the reference, and the
benchmarks. It must pass.

## Code

- Speed first, our own design for this card. Don't port another engine's structure.
- Every function does exactly what it should or fails with a clear error. No fake success, no silent fallback, no
  special-casing one input.
- clang-format and rustfmt; warnings are errors (`-Werror`, `clippy -D warnings`).
- Short functions and files. Clear names; standard math names are fine in kernels.
- Comments only for a why the code cannot show: a hardware quirk, a measured choice, a non-obvious invariant, the
  issue a workaround is for. Most new code needs none. Not a why: what a field, parameter, return value or file is;
  a shape or unit (put it in the name or type); usage text or env-var lists (README or `--help`); section banners;
  closing-brace labels other than clang-format's namespace ones. In every file a change touches, delete the old
  comments that break this in the same change; files it doesn't touch stay as they are.
- No dead or commented-out code. No TODOs: open an issue.
- `unsafe` Rust only in the CUDA bridge, with a one-line reason each.
- Few dependencies. Third-party code is a submodule built from source, never copied in.

## Tests and speed

- Every fast kernel has a test against the reference path; every fixed bug gets a regression test.
- Every kernel has a benchmark reporting GB/s and % of 862 GB/s. A slower change is not merged unless it gains
  hard-benchmark items beyond chance.
- Quality only goes up: a change that moves the numbers (rounding-level or more, a sampling, reasoning or weight change
  beyond the owner's requirements above) loses no items beyond chance on the hard benchmark against main, then passes
  the recall and refusal checks, before it serves; one that gains items beyond chance may cost speed. The kernel tests
  against the reference path and the oracle dumps are engineering checks, not the judge of quality.
- Speed claims show main and the change, measured on the target GPU in the same run.

## GitHub workflow

- An issue for every task and bug. One branch per topic (worktrees), one PR per branch with `Fixes #N`.
- Label every issue and PR (type, area, priority p0-p2, status) and put it in a milestone; keep labels current.
- Conventional Commits for commits and PR titles. A commit states what changed and its measured result.
- PR body follows the template: What, Tested, checklist.
- Merge your own PR once `tools/check.sh` passes and the diff review is clean.
- Review the diff before pushing. Push often.
- Docs change in the same commit as the code they describe.
- Few, short markdown files. Notes, reports and logs go in the PR or issue, not the repo.
- Author `milescoviello`. No AI-use disclosure (no AI co-author lines or notes). No emojis.

## GPU use

Run GPU tests only when no other workload (a model server, a game, another GPU app holding 1 GiB or more) is on the
GPU: check `nvidia-smi` first. Leave nothing running.
