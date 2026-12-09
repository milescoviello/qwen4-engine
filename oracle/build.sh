#!/bin/bash
# builds q4oracle against the llama.cpp build tree
L=${LLAMA_CPP_DIR:?}; cd "$(dirname "$0")"
g++ -O2 -std=c++17 q4oracle.cpp -o q4oracle -I$L/include -I$L/ggml/include -I$L/common -I$L/vendor -L$L/build/bin \
    -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,$L/build/bin
