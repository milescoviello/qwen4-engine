#!/bin/bash
# Installs this tree's build: q4serve and libq4.so (beside it, where q4serve finds it) into DEST with VERSION (the
# commit) and RESULTS (the release gate's results, the next release's baseline). The earlier build stays beside it as
# DEST-<commit>. The running server keeps its own copy open until it is restarted.
#   tools/install.sh DEST RESULTS
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# = 2 ] || { echo "usage: tools/install.sh DEST RESULTS"; exit 2; }
DEST=${1%/} RES=$2
git diff --quiet HEAD || { echo "install: the tree has changes that are not committed"; exit 1; }
[ -f "$RES/hard.json" ] && [ -f "$RES/four.json" ] && [ -f "$RES/one.json" ] ||
    { echo "install: $RES lacks the release gate's results"; exit 1; }
cmake -S core -B core/build -G Ninja > /dev/null
ninja -C core/build q4 > /dev/null
cargo build -q --release -p q4serve
rm -rf "$DEST.new"
mkdir -p "$DEST.new/results"
cp target/release/q4serve core/build/libq4.so "$DEST.new/"
cp "$RES"/hard.json "$RES"/four.json "$RES"/one.json "$DEST.new/results/"
git log -1 --format='%h %s' > "$DEST.new/VERSION"
if [ -d "$DEST" ]; then
    old=$(cut -d' ' -f1 "$DEST/VERSION" 2> /dev/null || date +%s)
    rm -rf "${DEST:?}-$old"
    mv "$DEST" "$DEST-$old"
fi
mv "$DEST.new" "$DEST"
echo "install: $(cat "$DEST/VERSION") in $DEST${old:+ (the earlier build in $DEST-$old)}"
