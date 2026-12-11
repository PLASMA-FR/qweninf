#!/usr/bin/env bash
# Run each placement in a fresh memory scope. Failed or unobservable GPU trials
# are never used as device measurements.
set -euo pipefail
model=${1:?supply the Qwen4 GGUF first shard or installed quant name}
out=${2:?supply a new output directory}
plasma=${PLASMA_BIN:-plasma}
tokens=${TOKENS:-256}
repeats=${REPEATS:-3}
mkdir -p "$out"
"$plasma" hardware --model "$model" > "$out/hardware.json"
success=0
run_case() {
    local label=$1
    shift
    "$plasma" benchmark --model "$model" --ctx 8192 --tokens "$tokens" --repeats "$repeats" \
        --engine avx2 --draft "$depth" --ram-limit 16G --output "$out/draft-$depth-$label" "$@"
}
for depth in 0 2; do
    run_case cpu --gpu-layers 0
    if [[ "$depth" == 2 ]]; then
        run_case cpu-fused --gpu-layers 0 --verify fused --dot vnni --draft-vocab 65536
    fi
    if ! compgen -G '/sys/class/drm/renderD*/device/vendor' >/dev/null ||
       ! grep -qix '0x8086' /sys/class/drm/renderD*/device/vendor; then
        echo 'No Intel render device. Skipping GPU comparisons.' >&2
        continue
    fi
    for entry in 1:1G 4:2G 8:3G 20:7G 42:14G; do
        layers=${entry%:*}
        if run_case "layers-$layers" --gpu-layers "$layers" --gpu-budget "${entry#*:}"; then
            success=$((success+1))
        else
            echo "Failed placement $layers at draft depth $depth" >&2
        fi
    done
    for mode in stock packed subgroup large; do
        if run_case "cpu-experts-$mode" --gpu-layers 42 --cpu-moe --xe-kernel "$mode" --gpu-budget 3500M; then
            success=$((success+1))
        else
            echo "Failed CPU-expert placement with $mode at draft depth $depth" >&2
        fi
    done
done
if [[ "$success" == 0 ]]; then
    echo 'No verified Iris Xe requests. Review device selection, memory limits and DRM telemetry.' >&2
    exit 1
fi
