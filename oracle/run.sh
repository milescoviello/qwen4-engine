#!/bin/bash
# oracle/run.sh IDS OUTDIR: llama.cpp (a build with qwen4exp support) reference dumps, one token at a time, weights on the GPU.
cd "$(dirname "$0")"
nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -qv kwin && { echo "another GPU app is running"; exit 1; }
mkdir -p "$2"
exec ./q4oracle -m $Q4_MODEL -ngl 99 -ot "per_layer_token_embd=CPU" \
    -c 8192 -t 8 -- "$1" "$2" l_last,hc_init,hc_mixed,linear_attn_out,attn_output,ffn_out,ffn_moe_topk,ffn_moe_weights_norm,ple_conv_out
