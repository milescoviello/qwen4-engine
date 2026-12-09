#!/bin/bash
# Builds q4oracle against a llama.cpp build tree with qwen4exp support.
set -euo pipefail
: "${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to a built llama.cpp checkout}"
L=$LLAMA_CPP_DIR
cd "$(dirname "$0")"
g++ -O2 -std=c++17 q4oracle.cpp -o q4oracle -I"$L/include" -I"$L/ggml/include" -I"$L/common" -I"$L/vendor" -L"$L/build/bin" \
    -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,"$L/build/bin"
