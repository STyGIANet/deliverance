#!/usr/bin/env bash
set -euo pipefail

# Run the fixed comparison (stock, thresh 0 MiB, thresh 64 MiB) through ezrun.sh for every
# model and dataset below, then plot each (model, dataset) group layer by layer.
#   bash deliverance/scripts/run_experiments.sh [PREFIX]
# Run from the repo root. PREFIX defaults to exp_<timestamp>. Output layout:
#   runs/<PREFIX>/<model>/<dataset>/<label>/rank*.jsonl   (+ plots/ with per-run timelines)
#   runs/<PREFIX>/<model>/<dataset>/<PREFIX>-<model>-<dataset>-step0-{layers,cumulative}.png
# File names use "-" between fields and "_" inside them (a "-" in PREFIX becomes "_").
# Other ezrun.sh settings (MAX_TOKENS, COALESCE, WARMUP) come from the environment and apply to
# every run; WARMUP defaults to 1 here (untimed prefill warmup). MODEL and DATASET are set here.

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX=${1:-exp_$(date +%Y%m%d_%H%M%S)}
name=${PREFIX//-/_}   # PREFIX as a name field
ROOT="runs/$PREFIX"
dataset_root="${DELIVERANCE_DATASET_ROOT:-/depot/shared/datasets/moe-inference-datasets}"

# model tag (folder and file names) and the ezrun.sh MODEL for it.
model_tags=("mixtral_8x7b")
model_args=("mistralai/Mixtral-8x7B-v0.1")

# Dataset files under $dataset_root (without .jsonl); the name is also the folder and name field.
datasets=("gsm8k" "longbench_qasper" "mixed_short_long")

# label (folder name = legend entry) and the ezrun.sh overrides for it.
labels=("stock" "thresh 0 MiB" "thresh 64 MiB")
overrides=(
    "DISPATCHER=alltoall"
    "DISPATCHER=decomposed_alltoall THRESH=0"
    "DISPATCHER=decomposed_alltoall THRESH=$((64 * 2**20))"
)

# Fail now rather than after earlier runs finish.
for ds in "${datasets[@]}"; do
    if [[ ! -s "$dataset_root/$ds.jsonl" ]]; then
        echo "Error: dataset not found: $dataset_root/$ds.jsonl" >&2
        exit 2
    fi
done
for model in "${model_tags[@]}"; do
    for ds in "${datasets[@]}"; do
        for label in "${labels[@]}"; do
            dir="$ROOT/$model/$ds/$label"
            if [[ -e "$dir" ]]; then
                echo "Error: $dir already exists; pick another PREFIX." >&2
                exit 2
            fi
        done
    done
done

total=$((${#model_tags[@]} * ${#datasets[@]} * ${#labels[@]}))
n=0
for m in "${!model_tags[@]}"; do
    model=${model_tags[$m]}
    for ds in "${datasets[@]}"; do
        group="$ROOT/$model/$ds"
        for i in "${!labels[@]}"; do
            label=${labels[$i]}
            n=$((n + 1))
            echo "=== [$n/$total] $model $ds $label"
            # shellcheck disable=SC2086  # overrides are intentionally word-split
            env WARMUP="${WARMUP:-1}" ${overrides[$i]} MODEL="${model_args[$m]}" DATASET="$ds" \
                TIMING_DIR="$group/$label" PREFIX="${model}-${ds}-${label// /_}" \
                bash "$here/ezrun.sh"
        done
        python "$here/plot_moe_layer_lines.py" "$group" --step 0 --prefix "${name}-${model}-${ds}"
    done
done
