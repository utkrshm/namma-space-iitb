#!/usr/bin/env bash
# 2DGS run on exactly the same prepared targets as the prior 3DGS experiment.
set -euo pipefail
root=/home/utkarsh/namma-space-iitb-vyas/outputs/openings
experiment=/home/utkarsh/r2-wt/openings/experiments/mirror-seg-n-depth
project=/home/utkarsh/r2-wt/depth/spacegen
dataset="$root/reflective-splat-dataset-512-silica-fine-v4"
previous="$root/reflective-splat-train-512-silica-fine-v4"
output="$root/reflective-splat-2dgs-512-silica-fine-v1"
export PYTHONPATH="/home/utkarsh/r2-wt/planes/spacegen/src:$experiment/splat-adapter:$experiment/splat-2dgs"
export HF_HOME=/home/utkarsh/data/3dref/weights/huggingface

if [[ -z "${HERDR_PANE_ID:-}" || -e "$output" ]]; then
    printf 'Missing delivery context or output already exists; aborting.\n' >&2
    exit 1
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
    printf 'GPU compute already occupied; aborting.\n' >&2
    exit 1
fi
uv run --no-sync --project "$project" python -u "$experiment/splat-2dgs/train_2dgs.py" \
    --reuse-planar-from "$previous" --dataset "$dataset" --output "$output" \
    --steps 30000 --resolution 512 --max-gaussians 1500000 \
    --gpu-memory-fraction 0.85 --temporary-previews
uv run --no-sync --project "$project" python -u /tmp/opencode/send_15_splat_comparisons.py \
    --dataset "$dataset" --splat "$output/splat" --renderer 2dgs
