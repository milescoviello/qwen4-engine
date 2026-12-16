#!/bin/bash
# The release gate (AGENTS.md): this tree's build against the installed one, both served as they are used with TOTAL
# cells shared. Each of these blocks a release: the hard benchmark's gates against the installed build's run
# (bench/BENCH.md); real Claude Code, four agents sharing the budget and one with the 1M window (bench/gate.py), every
# agent done and both compactions working; tokens read again none or fewer than the installed build's; a conversation
# the installed build parked going on in this one from its file; the system's available RAM never under Q4_RAM_FREE_GB
# (4 GiB) in the runs. Results go to core/build/release; the installed build's come from INSTALLED_DIR/results, or are
# measured first into core/build/release/base. Needs what bench/hard.py and bench/gate.py need, and a free GPU.
#   tools/release.sh INSTALLED_DIR TOTAL
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# = 2 ] || { echo "usage: tools/release.sh INSTALLED_DIR TOTAL"; exit 2; }
INST=$(cd "$1" && pwd) TOTAL=$2
FLOOR=$(awk -v g="${Q4_RAM_FREE_GB:-4}" 'BEGIN { printf "%d", g * 1024 }')
OUT=core/build/release
# the runs' folders hold the servers' park files: on disk, beside the results
export TMPDIR=$PWD/$OUT/tmp
mkdir -p "$OUT/base" "$TMPDIR"
cmake -S core -B core/build -G Ninja > /dev/null && ninja -C core/build q4 > /dev/null &&
    cargo build -q --release -p q4serve || { echo "release: the build failed"; exit 1; }
NEW=$PWD/target/release/q4serve
fail=0
no() { echo "release: FAIL: $*"; fail=1; }
# the hard benchmark on BINARY served as it is used, into OUT.json
hard() {
    local port pid park
    port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    park=$(mktemp -d)
    Q4_PORT=$port Q4_SESSIONS=4 Q4_CTX=1048576 Q4_TOTAL_CTX=$TOTAL Q4_VRAM_CELLS=0 Q4_LOOP_GUARD=1 Q4_PARK=$park \
        Q4_CHATS=$park/chats "$1" > "$2.log" 2>&1 &
    pid=$!
    for _ in $(seq 300); do curl -sf "127.0.0.1:$port/health" > /dev/null && break; sleep 2; done
    python3 bench/hard.py run --url "http://127.0.0.1:$port" --out "$2" > /dev/null
    kill $pid
    wait $pid 2> /dev/null
    rm -rf "$park"
}
# the installed build's result FILE, measured first when it has none: FILE COMMAND...
base() {
    local f=$1
    shift
    [ -f "$INST/results/$f" ] && { echo "$INST/results/$f"; return; }
    [ -f "$OUT/base/$f" ] || "$@" > /dev/null
    echo "$OUT/base/$f"
}
BH=$(base hard.json hard "$INST/q4serve" "$OUT/base/hard.json")
B4=$(base four.json python3 bench/gate.py four "$INST/q4serve" "$TOTAL" "$OUT/base/four.json")
B1=$(base one.json python3 bench/gate.py one "$INST/q4serve" "$TOTAL" "$OUT/base/one.json")
hard "$NEW" "$OUT/hard.json"
python3 bench/hard.py report "$OUT/hard.json" --base "$BH" || no "the hard benchmark against the installed build"
python3 bench/gate.py four "$NEW" "$TOTAL" "$OUT/four.json" || no "four agents"
python3 bench/gate.py one "$NEW" "$TOTAL" "$OUT/one.json" || no "one agent"
python3 bench/gate.py upgrade "$INST/q4serve" "$NEW" "$OUT/upgrade.json" || no "the upgrade from the installed build"
python3 - "$OUT" "$B4" "$B1" "$TOTAL" "$FLOOR" << 'EOF' || fail=1
import json, sys
out, b4, b1, total, floor = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
ok = True
for mode, base in (("four", b4), ("one", b1)):
    new = json.load(open(f"{out}/{mode}.json"))["totals"].get("read_again")
    old = json.load(open(base))["totals"].get("read_again")
    good = new == 0 or (new is not None and old is not None and new < old)
    print(f"release: {mode}: read again {new} tokens, the installed build {old}: {'ok' if good else 'FAIL'}")
    ok &= good
ram = [json.load(open(f"{out}/{m}.json"))["ram"] for m in ("four", "one")]
low = min(r["avail_min_mib"] for r in ram)
print(f"release: the system's least available RAM in the runs {low} MiB, floor {floor} MiB: "
      f"{'ok' if low >= floor else 'FAIL'}; engine RAM peak {max(r['peak_mib'] for r in ram)} MiB, "
      f"with {total} cells full {max(r['full_mib'] for r in ram)} MiB")
sys.exit(0 if ok and low >= floor else 1)
EOF
[ $fail = 0 ] && echo "release: ok" || echo "release: FAILED"
exit $fail
