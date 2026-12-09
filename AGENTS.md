# AGENTS.md

Rules for anyone (human or agent) working in this repo.

## What this is

Our own single-slot decode engine for Qwen4-35B-A3B Heretic (IQ4_XS GGUF) on the RTX 5090 Laptop GPU (sm_120, 82 SMs,
24 GB, ~862 GB/s measured). Goal: 600 tok/s on both the code benchmark and real agent sessions, output equal to
today's (Strata) up to rounding. Plan, byte budget and verification log: [DESIGN.md](DESIGN.md).

## Layout

- `core/` CUDA C++ (kernels, GGUF reader, reference path). CMake + Ninja, sm_120 only.
- `oracle/` llama.cpp reference dumps (`q4oracle`, built against a llama.cpp with qwen4exp support).
- Rust host (server, tokenizer, caching) comes next, in its own crates.

## Build and check

```sh
cmake -S core -B core/build -G Ninja && ninja -C core/build
oracle/build.sh                                  # once
oracle/run.sh oracle/p32.ids oracle/d32          # reference dumps
core/build/q4check MODEL.gguf oracle/p32.ids oracle/d32
python3 oracle/kl.py oracle/d32/logits.f32 oracle/d32/ours.logits.f32
```

## Rules

- **Speed first, own design.** Every kernel is built for this card and measured against the memory line (GB/s and
  % of 862). Don't port another engine's structure; borrow a small helper at most.
- **Quality is fixed.** No change to sampling or weights. Rounding-level changes ship only with KL at the noise
  floor against the reference (see DESIGN.md's verification log), plus recall and refusal checks before it becomes the serving default.
- **Measure, don't assume.** A claim of "faster" or "correct" needs a number from a run in the commit message or
  DESIGN.md.
- **Comments:** only where useful and necessary. No restating the code.
- **Commits:** small, one working piece each, pushed right away (the owner watches the repo). Author
  `milescoviello`. No secrets, no personal data.
- **GPU etiquette:** don't use the GPU while another model server is running, a game runs, or another GPU app is up. Check
  `nvidia-smi` first. Leave nothing running afterwards.
