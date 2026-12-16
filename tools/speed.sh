#!/bin/bash
# The merge gate's speed: a change against main on the target GPU in the same run. Replays: one session (code, 1024
# tokens), four sessions (code, 256 each), four sessions at 250k (Q4_SPEED_CELLS K/V cells a session in VRAM, the rest
# in pinned memory), and a cold 20k-token prompt read in chunks. Each replay runs in pairs, main and the change back to
# back, the one going first taking turns (the card's clocks drift as it heats); the median of the pairs' ratios counts
# (every run is printed), and a replay more than 1% below main fails. Three pairs, two at 250k. Q4_SPEED_REPLAYS picks
# some (default: all four). Needs both trees built (core/build), Q4_MODEL, Q4_DF2, Q4_DF2_VOCAB and Q4_LONG_IDS
# (a prompt of 250k tokens or more: comma-separated token ids, as the tools read them), GNU awk and a free GPU.
#   tools/speed.sh MAIN_TREE CHANGE_TREE
set -euo pipefail
[ $# = 2 ] || { echo "usage: tools/speed.sh MAIN_TREE CHANGE_TREE"; exit 2; }
: "${Q4_MODEL:?set Q4_MODEL}" "${Q4_DF2:?set Q4_DF2}" "${Q4_DF2_VOCAB:?set Q4_DF2_VOCAB}"
: "${Q4_LONG_IDS:?set Q4_LONG_IDS}"
CODE=$(cd "$(dirname "$0")/.." && pwd)/oracle/code.ids
CELLS=${Q4_SPEED_CELLS:-28000}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
tr ',' '\n' < "$Q4_LONG_IDS" | awk 'NR <= 20480' | paste -sd, > "$TMP/pre20k.ids"
# a replay's output whatever its exit status: the replays skip the greedy reference, so their equality verdicts mean
# nothing here (tools/check.sh holds the outputs to it); only the speed line counts
run() { "$@" 2>&1 || true; }
# one replay's tok/s: NAME TREE
replay() {
    local b=$2/core/build
    case $1 in
    one) run env Q4_SKIP_GREEDY=1 "$b/q4spec" "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" "$CODE" 1024 |
        sed -n 's/^with drafts:.* \([0-9.]*\) tok\/s.*/\1/p' ;;
    four) run env Q4_SESSIONS=4 Q4_SKIP_GREEDY=1 "$b/q4spec" "$Q4_MODEL" "$Q4_DF2" "$Q4_DF2_VOCAB" "$CODE" 256 |
        sed -n 's/.*sessions batched:.* \([0-9.]*\) tok\/s in all.*/\1/p' ;;
    four250k) run env Q4_SESSIONS=4 Q4_VRAM_CELLS=$CELLS Q4_SKIP_GREEDY=1 "$b/q4spec" "$Q4_MODEL" "$Q4_DF2" \
        "$Q4_DF2_VOCAB" "$Q4_LONG_IDS" 256 | sed -n 's/.*sessions batched:.* \([0-9.]*\) tok\/s in all.*/\1/p' ;;
    read20k) run "$b/q4prefill" "$Q4_MODEL" "$TMP/pre20k.ids" 16 | sed -n 's/.*chunked: \([0-9.]*\) tok\/s.*/\1/p' ;;
    esac
}
fail=0
printf '%-9s %11s %10s %7s %s\n' replay 'main (mean)' change ratio 'runs (main / change); ratio: median of the pairs'
for r in ${Q4_SPEED_REPLAYS:-one four four250k read20k}; do
    runs="" ratios=""
    for i in $(seq $([ $r = four250k ] && echo 2 || echo 3)); do
        if [ $((i % 2)) = 1 ]; then
            x=$(replay $r "$1" | tail -1)
            y=$(replay $r "$2" | tail -1)
        else
            y=$(replay $r "$2" | tail -1)
            x=$(replay $r "$1" | tail -1)
        fi
        [ -n "$x" ] && [ -n "$y" ] || { echo "speed: replay $r gave no speed"; exit 1; }
        runs="$runs $x/$y"
        ratios="$ratios $(echo "$x $y" | awk '{printf "%.4f", $2 / $1}')"
    done
    read -r m c ratio < <(echo "$runs" | tr ' /' '\n ' | awk -v q="$ratios" 'NF == 2 { a += $1; b += $2; n++ }
        END { k = split(q, v, " "); asort(v); r = k % 2 ? v[(k + 1) / 2] : (v[k / 2] + v[k / 2 + 1]) / 2
              printf "%.1f %.1f %.3f\n", a / n, b / n, r }')
    printf '%-9s %11.1f %10.1f %7s %s\n' $r "$m" "$c" "$ratio" "$runs"
    awk -v q="$ratio" 'BEGIN { exit !(q < 0.99) }' && { echo "speed: $r is slower than main"; fail=1; }
done
[ $fail = 0 ] && echo "speed: ok"
exit $fail
