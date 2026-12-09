#!/usr/bin/env bash
# Each run gets its own compiler, profile directory and output prefix.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?supply a new output directory}
model=${2:?supply the official GGUF first shard}
mkdir -p "$out"
out=$(cd "$out" && pwd)
for compiler in gcc clang; do
    if [[ "$compiler" == gcc ]]; then cpp=g++; else cpp=clang++; fi
    command -v "$compiler" >/dev/null || continue
    command -v "$cpp" >/dev/null || continue
    for isa in avx2 avx512; do
        if [[ "$isa" == avx512 ]]; then
            grep -qw avx512_vnni /proc/cpuinfo && grep -qw avx512vbmi /proc/cpuinfo || continue
            wide=ON
        else
            wide=OFF
        fi
        for lto in OFF ON; do
            id="$compiler-$isa-lto-$lto"
            build="$out/$id/build"
            prefix="$out/$id/install"
            CC="$compiler" CXX="$cpp" cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INTERPROCEDURAL_OPTIMIZATION="$lto" \
                -DGGML_NATIVE=OFF -DGGML_AVX512="$wide" -DGGML_AVX512_VBMI="$wide" -DGGML_AVX512_VNNI="$wide"
            cmake --build "$build" --target application -j "${PLASMA_JOBS:-4}"
            ctest --test-dir "$build" --output-on-failure
            cmake --install "$build"
            "$prefix/bin/plasma" benchmark --model "$model" --ctx 8192 --tokens 256 --repeats 3 --output "$out/$id/report"
        done
    done
done

