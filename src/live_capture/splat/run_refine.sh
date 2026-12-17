#!/bin/bash
# Stage 1: pose + exposure alignment of every frame against the frozen epoch-12 splat.
cd /home/utkarsh/final_capture/splat
source /home/utkarsh/namma-space-iitb-vyas/spacegen/scripts/env.sh >/dev/null 2>&1
export PATH=/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin:$PATH
python -u pose_refine.py --checkpoint training_mvsa/checkpoint.pt --out refine --chunk 24 2>&1 | grep --line-buffered -v "^I2026"
status=${PIPESTATUS[0]}
echo "$(date) pose_refine exit $status"
