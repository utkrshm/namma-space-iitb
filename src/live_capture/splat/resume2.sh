#!/bin/bash
F=/home/utkarsh/final_capture; S=/home/utkarsh/namma-space-iitb-vyas/spacegen
cd $S && source scripts/env.sh >/dev/null 2>&1; export PATH=$S/.venv/bin:$PATH
cd $F/splat
DEPTH_DIR=depth_mvsa PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $S/.venv/bin/python -u train_fast.py training_mvsa --epochs 12 --batch 4 --packed --workers 10 --cap 8000000 \
  --relocate-epochs 0 --decay-steps 21800 --poses-swap $F/splat/poses_corrected.json --schedule 1,0.5,0.5,1,1,1,1,1,1,1,1,1 >> training_mvsa.log 2>&1
status=$?; echo "$(date) training exit $status"
