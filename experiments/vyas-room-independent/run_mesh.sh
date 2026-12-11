#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/vyas-room-mcmc-direct-20261128"
LOG_DIR="$OUTPUT_ROOT/logs"
PYTHON="/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python"
RUNNER="$SCRIPT_DIR/build_rgb_depth_mesh.py"
export PYTHONPATH="/home/utkarsh/namma-r2/spacegen/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/mesh-$(date +%Y%m%dT%H%M%S)-$$.log"
exec > >(tee -a "$LOG_FILE") 2>&1

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:+$PYTORCH_CUDA_ALLOC_CONF,}expandable_segments:True"
echo "[$(date --iso-8601=seconds)] mesh starting concurrently; log=$LOG_FILE"
"$PYTHON" "$RUNNER"
echo "[$(date --iso-8601=seconds)] mesh completed"
