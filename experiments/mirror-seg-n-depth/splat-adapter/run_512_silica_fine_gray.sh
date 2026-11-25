#!/usr/bin/env bash
# SILICA-only masked, original colors and finer grain; previews are temporary.
set -euo pipefail

root=/home/utkarsh/namma-space-iitb-vyas/outputs/openings
code=/home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth/splat-adapter
project=/home/utkarsh/r2-wt/depth/spacegen
dataset="$root/reflective-splat-dataset-512-silica-fine-v4"
output="$root/reflective-splat-train-512-silica-fine-v4"
export PYTHONPATH="/home/utkarsh/r2-wt/planes/spacegen/src:$code"
export HF_HOME=/home/utkarsh/data/3dref/weights/huggingface

if [[ -z "${HERDR_PANE_ID:-}" ]]; then
    printf 'Missing requesting-pane Telegram context; aborting.\n' >&2
    exit 1
fi
if [[ -e "$dataset" || -e "$output" ]]; then
    printf 'Output already exists; aborting without overwriting.\n' >&2
    exit 1
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
    printf 'GPU compute already occupied; aborting.\n' >&2
    exit 1
fi

uv run --no-sync --project "$project" python -u "$code/prep_dataset.py" \
    --max-depth 50 \
    --rgb-size 512 --mask-source silica --gray-low 169 --gray-high 211 \
    --grain-cell-m 0.025 --output "$dataset"
uv run --no-sync --project "$project" python -u "$code/validate_dataset.py" \
    "$dataset" --no-spotcheck

if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
    printf 'GPU compute occupied after preparation; aborting.\n' >&2
    exit 1
fi
uv run --no-sync --project "$project" python -u "$code/train_experiment.py" \
    --dataset "$dataset" --output "$output" --steps 30000 --resolution 512 \
    --max-gaussians 1500000 --gpu-memory-fraction 0.85 --temporary-previews
uv run --no-sync --project "$project" python -u /tmp/opencode/send_15_splat_comparisons.py \
    --dataset "$dataset" --splat "$output/splat"
