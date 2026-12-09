#!/usr/bin/env bash
set -euo pipefail
model=${1:?supply the Qwen4 GGUF first shard}
out=${2:?supply the output directory}
plasma=${PLASMA_BIN:-plasma}
mkdir -p "$out"
"$plasma" hardware --model "$model" > "$out/hardware.json"
for layers in 0 1 4 8 20 41; do
    "$plasma" benchmark --model "$model" --gpu-layers "$layers" --gpu-budget "${PLASMA_GPU_LIMIT:-2G}" \
        --ctx 8192 --tokens 256 --repeats 3 --output "$out/layers-$layers" || echo "Failed at $layers layers" >&2
done
