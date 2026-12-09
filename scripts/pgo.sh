#!/usr/bin/env bash
# GCC requires identical object paths between profile generation and reuse.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:?supply a new work directory}
model=${2:?supply the official first GGUF shard}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
profile="$dir/counters"
for phase in generate use; do
    flags="-fprofile-$phase=$profile"
    if [[ "$phase" == use ]]; then flags="$flags -fprofile-correction"; fi
    CC=gcc CXX=g++ cmake -S "$root" -B "$dir/build" -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$dir/install"
    cmake --build "$dir/build" --target application -j "${PLASMA_JOBS:-4}"
    cmake --install "$dir/build"
    "$dir/install/bin/plasma" benchmark --model "$model" --ctx 8192 --tokens 128 --repeats 2 --output "$dir/$phase"
done

