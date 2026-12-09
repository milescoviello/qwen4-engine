# qwen4-engine

A single-slot decode engine for Qwen4-35B-A3B Heretic (IQ4_XS GGUF) on an RTX 5090 Laptop GPU. The decode path uses
persistent CUDA kernels that stream each layer's weights at close to full memory speed. The goal is about 600 tok/s
on code, with output matching Strata's up to rounding.

Status: design and reference stage. See [DESIGN.md](DESIGN.md) for the model math, the per-step byte budget and the
milestones.

- `src/`: the decode core (CUDA C++, sm_120).
