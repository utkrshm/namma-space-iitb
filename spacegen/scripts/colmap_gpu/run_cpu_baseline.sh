#!/usr/bin/env bash
# CPU baseline with the pycolmap wheel the pipeline uses today (spacegen/.venv), run one after another.
set -u
PY=/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin/python
S=$(dirname "$0")
OUT=/home/utkarsh/namma-space-iitb-vyas/outputs/colmap-gpu-bench
RUNS=/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen
while pgrep -f "bench_mapper.py" >/dev/null; do sleep 10; done
for spec in room_m_block_v4:cpu_s0 room_m_block_v4:cpu_s0_repeat new_home_r2:cpu_s0; do
  run=${spec%%:*}; name=${spec##*:}
  mkdir -p "$OUT/$run"
  $PY -I "$S/bench_mapper.py" --database "$RUNS/$run/sfm/database.db" --images "$RUNS/$run/frames/images" \
      --out "$OUT/$run/$name" --device cpu > "$OUT/$run/$name.log" 2>&1
  status=$?
  echo "$(date +%T) $run $name exit $status" >> "$OUT/queue.log"
done
