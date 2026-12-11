#!/usr/bin/env bash
# Round 2: dense GPU Schur for bundle adjustment, and repeat runs on new_home (run-to-run spread).
set -u
GPU=$HOME/micromamba/envs/colmap-build/bin/python
CPU=/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python
S=$(dirname "$0")
OUT=/home/utkarsh/namma-space-iitb-vyas/outputs/colmap-gpu-bench
RUNS=/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen
run() {  # python run name device extra...
  local py=$1 run=$2 name=$3 device=$4; shift 4
  $py -I "$S/bench_mapper.py" --database "$RUNS/$run/sfm/database.db" --images "$RUNS/$run/frames/images" \
      --out "$OUT/$run/$name" --device "$device" "$@" > "$OUT/$run/$name.log" 2>&1
  local status=$?
  echo "$(date +%T) $run $name exit $status" >> "$OUT/queue.log"
}
run $GPU room_m_block_v4 dense_s0 gpu --dense-gpu-max 1500
run $GPU new_home_r2 dense_s0 gpu --dense-gpu-max 1500
run $CPU new_home_r2 cpu_s0_repeat cpu
run $GPU new_home_r2 cudss_s0_repeat gpu
