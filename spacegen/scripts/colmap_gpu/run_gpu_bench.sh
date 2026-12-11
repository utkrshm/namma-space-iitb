#!/usr/bin/env bash
# GPU runs with the source-built pycolmap (Ceres 2.3 + cuDSS, Caspar) in ~/micromamba/envs/colmap-build.
set -u
PY=$HOME/micromamba/envs/colmap-build/bin/python
S=$(dirname "$0")
OUT=/home/utkarsh/namma-space-iitb-vyas/outputs/colmap-gpu-bench
RUNS=/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen
for spec in "room_m_block_v4:cudss_s0:ceres" "room_m_block_v4:caspar_s0:caspar" "new_home_r2:cudss_s0:ceres" "new_home_r2:caspar_s0:caspar" "room_m_block_v4:cudss_s0_repeat:ceres"; do
  IFS=: read -r run name backend <<< "$spec"
  $PY -I "$S/bench_mapper.py" --database "$RUNS/$run/sfm/database.db" --images "$RUNS/$run/frames/images" \
      --out "$OUT/$run/$name" --device gpu --backend "$backend" > "$OUT/$run/$name.log" 2>&1
  status=$?
  echo "$(date +%T) $run $name exit $status" >> "$OUT/queue.log"
done
