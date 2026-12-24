#!/bin/bash
set -euo pipefail
if [ "${1:-}" = --help ]; then
    cat <<'USAGE'
tools/check.sh: format, -Werror build, the Rust crates' tests, kernel tests against the reference, the reference
against the llama.cpp oracle, and negative controls that must fail. Needs Q4_MODEL, Q4_DF2, Q4_DF2_VOCAB, the oracle
dumps (Q4_ORACLE_DIR), the long-context oracle logits (Q4_ORACLE_LONG), a python with PyTorch (Q4_TRAIN_PYTHON) and a
free GPU; M5_MODEL (a Mistral 5 Nano checkpoint directory) adds its tests, M5_EXPERTS (its m5repack expert file)
the expert-file case; MG_MODEL (the Muse Glimmer GGUF) and MG_DRAFTER (its DFlash2 pack) add Muse Glimmer's.
USAGE
    exit 0
fi
cd "$(dirname "$0")/.."
: "${Q4_MODEL:?set Q4_MODEL to the IQ4_XS GGUF}"
: "${Q4_DF2:?set Q4_DF2 to the DFlash2 drafter pack}"
: "${Q4_DF2_VOCAB:?set Q4_DF2_VOCAB to the token ids the drafter head scores (int32)}"
: "${Q4_TRAIN_PYTHON:?set Q4_TRAIN_PYTHON to a python with PyTorch (CUDA) for the drafter fine-tuning check}"
ORACLE=${Q4_ORACLE_DIR:-oracle/d32}
[ -f "$ORACLE/logits.f32" ] || { echo "check: no oracle dumps in $ORACLE (make them with oracle/run.sh oracle/p32.ids $ORACLE)"; exit 1; }
LONG=${Q4_ORACLE_LONG:-oracle/dlong}
[ -f "$LONG/logits.f32" ] || { echo "check: no long-context logits in $LONG (make them with Q4_ORACLE_FROM=2040 oracle/run.sh oracle/long.ids $LONG logits)"; exit 1; }
SRC=$(git ls-files 'core/*.cpp' 'core/*.cu' 'core/*.cuh' 'core/*.hpp' 'core/*.h' 'core/*.c' 'oracle/*.cpp')
clang-format --dry-run -Werror $SRC
cmake -S core -B core/build -G Ninja > /dev/null
ninja -C core/build
must_pass() { "$@" > /tmp/q4check.$$ 2>&1 || { tail -20 /tmp/q4check.$$; echo "check: FAILED: $*"; exit 1; }; tail -1 /tmp/q4check.$$; }
must_fail() { if Q4_PERTURB=1 "$@" > /dev/null 2>&1; then echo "check: negative control passed: $*"; exit 1; fi; echo "negative control fails as it should: $1"; }
cargo fmt --check
cargo clippy --release --workspace --all-targets -- -D warnings
must_pass cargo test --release -p q4tok --test llama_ids
must_fail cargo test --release -p q4tok --test llama_ids
must_pass cargo test --release -p q4tok --test chat_ids
must_fail cargo test --release -p q4tok --test chat_ids
must_pass cargo test --release -p q4tok --test loops
must_pass cargo test --release -p q4tok --test cached
must_pass cargo test --release -p q4tok --test long_runs
must_pass cargo test --release --workspace --lib --bins
must_pass python3 bench/hard.py selftest
if nvidia-smi --query-compute-apps=used_memory,process_name --format=csv,noheader,nounits |
    awk -F', ' '$1 >= 1024 && $2 !~ /kwin/ { found = 1 } END { exit !found }'; then
    echo "check: the GPU is in use"; exit 1
fi
must_pass core/build/q4mmv "$Q4_MODEL"
must_fail core/build/q4mmv "$Q4_MODEL" blk.3.attn_q.weight
must_pass core/build/q4bf16 "$Q4_MODEL"
must_fail core/build/q4bf16 "$Q4_MODEL" blk.0.hc_attn_up.weight
must_pass core/build/q4gdn
must_fail core/build/q4gdn
must_pass core/build/q4attn
must_fail core/build/q4attn
must_pass core/build/q4hc "$Q4_MODEL"
must_fail core/build/q4hc "$Q4_MODEL" blk.0.hc_attn_
must_pass core/build/q4df2 "$Q4_DF2"
must_fail core/build/q4df2 "$Q4_DF2" layers.0.self_attn.k_proj.weight
must_pass core/build/q4draft "$Q4_DF2" "$Q4_MODEL" "$Q4_DF2_VOCAB"
must_fail core/build/q4draft "$Q4_DF2" "$Q4_MODEL" "$Q4_DF2_VOCAB"
must_pass core/build/q4moe "$Q4_MODEL"
must_fail core/build/q4moe "$Q4_MODEL"
must_pass core/build/q4engine "$Q4_MODEL" oracle/p32.ids "$ORACLE" 8
must_pass core/build/q4spec "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 256
must_fail core/build/q4spec "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 128
must_pass core/build/q4mmg "$Q4_MODEL"
must_fail core/build/q4mmg "$Q4_MODEL"
must_pass env Q4_ORACLE_FROM=2040 core/build/q4prefill "$Q4_MODEL" oracle/long.ids 8 "$LONG"
must_fail env Q4_ORACLE_FROM=2040 core/build/q4prefill "$Q4_MODEL" oracle/long.ids 8 "$LONG"
must_pass env Q4_VRAM_CELLS=1024 Q4_ORACLE_FROM=2040 core/build/q4prefill "$Q4_MODEL" oracle/long.ids 8 "$LONG"
must_pass core/build/q4ckpt "$Q4_MODEL" oracle/code.ids 64
must_fail core/build/q4ckpt "$Q4_MODEL" oracle/code.ids 64
must_pass core/build/q4ple "$Q4_MODEL"
must_fail core/build/q4ple "$Q4_MODEL"
must_pass core/build/q4sample
must_fail core/build/q4sample
if [ -n "${M5_MODEL:-}" ]; then
    must_pass core/build/m5test "$M5_MODEL"
    must_fail core/build/m5test "$M5_MODEL"
    must_pass core/build/m5park "$M5_MODEL" "${TMPDIR:-/tmp}/m5park.$$"
    must_fail core/build/m5park "$M5_MODEL" "${TMPDIR:-/tmp}/m5park.$$"
    must_pass core/build/m5kv "$M5_MODEL" "${TMPDIR:-/tmp}/m5park.$$"
    must_fail core/build/m5kv "$M5_MODEL" "${TMPDIR:-/tmp}/m5park.$$"
    rm -f "${TMPDIR:-/tmp}/m5park.$$"
    must_pass core/build/m5draft "$M5_MODEL"
    must_fail core/build/m5draft "$M5_MODEL"
    must_pass core/build/m5span "$M5_MODEL"
    must_fail core/build/m5span "$M5_MODEL"
    must_pass cargo test --release -p q4tok --test tekken_ids
    must_fail cargo test --release -p q4tok --test tekken_ids
fi
if [ -n "${MG_MODEL:-}" ]; then
    : "${MG_DRAFTER:?set MG_DRAFTER to the Muse Glimmer drafter pack}"
    must_pass core/build/mgtest "$MG_MODEL"
    must_fail core/build/mgtest
    mapfile -t ids < <(seq 1000 1300)
    must_pass core/build/mgrun "$MG_MODEL" --ctx 8192 --drafter "$MG_DRAFTER" --park-check "${TMPDIR:-/tmp}/mgpark.$$" \
        "${ids[@]}"
    rm -f "${TMPDIR:-/tmp}/mgpark.$$"
fi
must_pass core/build/q4capi "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 128
must_fail core/build/q4capi "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 128
must_pass env Q4_ATTN_TOK=1 core/build/q4capi "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/long.ids 128
SMALL="Q4_EXPERT_VRAM_MIB=5000 Q4_PREFILL_CHUNKS=4"
must_pass env $SMALL core/build/q4group "$Q4_MODEL" oracle/long.ids 32
must_fail env $SMALL core/build/q4group "$Q4_MODEL" oracle/long.ids 32
must_pass env $SMALL Q4_CPU_EXPERTS=8 Q4_EXPERT_ADAPT=1 core/build/q4capi "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" \
    oracle/code.ids 128
must_pass core/build/q4layout "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 256
must_fail core/build/q4layout "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 256
must_pass core/build/q4layout "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 64 70000 0
must_pass env Q4_SESSIONS=4 core/build/q4spec "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 128
must_fail env Q4_SESSIONS=4 core/build/q4spec "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids 128
must_fail core/build/q4engine "$Q4_MODEL" oracle/p32.ids "$ORACLE" 8
must_pass env Q4_ORACLE_FROM=2040 core/build/q4engine "$Q4_MODEL" oracle/long.ids "$LONG" 8
must_fail env Q4_ORACLE_FROM=2040 core/build/q4engine "$Q4_MODEL" oracle/long.ids "$LONG" 8
TC=core/build/train-check
mkdir -p "$TC"
must_pass core/build/q4taps "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/code.ids "$TC" 512
must_pass core/build/q4rows "$Q4_MODEL" output.weight "$TC/head.bf16" "$Q4_DF2_VOCAB"
must_pass core/build/q4rows "$Q4_MODEL" token_embd.weight "$TC/embed.bf16"
must_pass "$Q4_TRAIN_PYTHON" train/check.py "$Q4_DF2" "$TC" "$TC/embed.bf16" "$TC/head.bf16" "$Q4_DF2_VOCAB"
must_fail "$Q4_TRAIN_PYTHON" train/check.py "$Q4_DF2" "$TC" "$TC/embed.bf16" "$TC/head.bf16" "$Q4_DF2_VOCAB"
must_pass "$Q4_TRAIN_PYTHON" train/taps_check.py core/build/q4taps "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/long.ids \
    "$TC/taps-check"
must_fail "$Q4_TRAIN_PYTHON" train/taps_check.py core/build/q4taps "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" oracle/long.ids \
    "$TC/taps-check"
must_pass core/build/q4check "$Q4_MODEL" oracle/p32.ids "$ORACLE"
must_fail core/build/q4check "$Q4_MODEL" oracle/p32.ids "$ORACLE" 8
cargo build --release -p q4serve -p q4checks
must_pass target/release/q4servecheck target/release/q4serve
rm -f /tmp/q4check.$$
echo "check: ok"
