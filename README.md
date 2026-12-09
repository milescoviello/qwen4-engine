# qwen4-engine

A single-slot decode engine for Qwen4-35B-A3B Heretic (IQ4_XS GGUF) on an RTX 5090 Laptop GPU. The decode path streams
each layer's weights at close to full memory speed on the int8 tensor cores. The goal is about 600 tok/s on code, with
output matching Strata's up to rounding.

Status: verified reference path and the first fast kernels. [DESIGN.md](DESIGN.md) has the model math, the per-step
byte budget and the milestones; [AGENTS.md](AGENTS.md) the rules for working here.

- `core/`: CUDA C++ (sm_120): GGUF reader, reference path, kernels, tests and benchmarks.
- `oracle/`: reference dumps from llama.cpp, used only to check results.
- `tools/check.sh`: the full local check.

MIT License, see [LICENSE](LICENSE).
