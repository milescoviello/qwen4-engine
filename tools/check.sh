#!/bin/bash
# Format, build (warnings are errors), then the GPU tests and benchmarks when the GPU is free.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${Q4_MODEL:?set Q4_MODEL to the IQ4_XS GGUF}"
MODEL=$Q4_MODEL
SRC=$(git ls-files 'core/*.cpp' 'core/*.cu' 'core/*.cuh' 'core/*.hpp' 'oracle/*.cpp')
clang-format --dry-run -Werror $SRC
cmake -S core -B core/build -G Ninja > /dev/null
ninja -C core/build
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -qv kwin; then
    echo "check: GPU busy, kernel tests and benchmarks skipped"; exit 1
fi
[ -x core/build/q4mmv ] && core/build/q4mmv "$MODEL"
if [ -f oracle/d32/logits.f32 ]; then
    core/build/q4check "$MODEL" oracle/p32.ids oracle/d32 | grep -E "agreement|routing" | cut -c1-200
fi
echo "check: ok"
