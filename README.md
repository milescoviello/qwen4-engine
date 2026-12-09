# qwen4-engine

A single-slot decode engine for Qwen4-35B-A3B Heretic (IQ4_XS GGUF) on an RTX 5090 Laptop GPU. The decode path streams
each layer's weights at close to full memory speed on the int8 tensor cores. The goal is about 600 tok/s on code, with
output matching the llama.cpp reference up to rounding.

Status: the whole forward pass runs on our own kernels and matches the reference; the DFlash2 drafter is being built.
[DESIGN.md](DESIGN.md) has the model math, the per-step byte budget and the milestones; [AGENTS.md](AGENTS.md) the
rules for working here.

- `core/`: CUDA C++ (sm_120): GGUF reader, reference path, kernels, tests and benchmarks.
- `oracle/`: reference dumps from llama.cpp, used only to check results.
- `tools/check.sh`: the full local check; needs `Q4_MODEL` (the GGUF), `Q4_DF2` (the drafter pack), `Q4_DF2_VOCAB`
  (the drafter head's token ids) and the oracle dumps (`Q4_ORACLE_DIR`, made by `oracle/run.sh`).

MIT License, see [LICENSE](LICENSE).
