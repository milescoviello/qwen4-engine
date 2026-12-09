#!/bin/bash
# Strata oracle dumps on the production weights: residual after every layer, routing, logits; decode path, greedy.
O=$(dirname "$0"); IDS=${1:-$O/p32.ids}; NEW=${2:-8}; TAG=${3:-p32}
nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -qv kwin && { echo "another GPU app is running"; exit 1; }
ARGS=$(python3 -c "
import json; a = json.load(open('$STRATA_CFG'))['args']; out = []; i = 0
drop2 = {'--conversation-cache-mib','--draft','--draft-model','--draft-fallback','--draft-tap','--spec','--draft-conf','--mtp-draft-vocab','--max-context','--kv-resident'}
while i < len(a):
    if a[i] in drop2: i += 2; continue
    out.append(a[i]); i += 1
print(' '.join(out))")
cd "$STRATA_DIR"
env STRATA_ARENA_MMAP=1 STRATA_GR_V3_PF=149 STRATA_EXPDEC=1 STRATA_B6_MMVQ_ROWS=1 STRATA_TOPK_SPLIT=1 STRATA_SCORES_RS=1 \
    STRATA_PLE_ASYNC_PF=1 STRATA_GDN_SPLIT=2 STRATA_ATTN_NV_TC=1 STRATA_QSA_SPLIT_ATTN=1 \
    timeout 900 "$STRATA_BIN" $ARGS --max-context 8192 --spec 2 --tokens-file $IDS --max-new $NEW --greedy \
    --dump-routing $O/$TAG.routing.bin --dump-logits $O/$TAG.logits.bin \
    > $O/$TAG.out 2> $O/$TAG.err < /dev/null
echo "rc=$?"; grep -E "dumped|^decode|output|tokens" $O/$TAG.out | tail -6; ls -la $O/$TAG.*.bin | awk '{print $5, $9}'
