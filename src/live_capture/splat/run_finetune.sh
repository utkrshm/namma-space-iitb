#!/bin/bash
# Stage 2: fine-tune the epoch-12 splat on the corrected poses (after pose alignment and the label check free the GPU).
F=/home/utkarsh/final_capture; cd $F/splat
until grep -q "pose_refine exit" refine.log; do sleep 15; done
grep -q "pose_refine exit 0" refine.log || { echo "$(date) pose alignment failed; not fine-tuning"; exit 1; }
until grep -q "verify exit" $F/labeling/verify/run.log; do sleep 15; done
source /home/utkarsh/namma-space-iitb-vyas/spacegen/scripts/env.sh >/dev/null 2>&1
export PATH=/home/utkarsh/namma-space-iitb-vyas/spacegen/.venv/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DEPTH_DIR=depth_mvsa
ARGS="--init training_mvsa/checkpoint.pt --poses refine/poses_refined.json --refine refine/refine.json --sharpness $F/inspect/diagnose.json --batch 4 --packed --workers 10 --cap 8000000"
echo "$(date) test: 60 steps"
python -u train_refine.py training_refine_test $ARGS --epochs 4 --bench 60 2>&1 | grep -v "^I2026"
status=${PIPESTATUS[0]}
rm -rf training_refine_test
[ $status -eq 0 ] || { echo "$(date) test failed (exit $status); not fine-tuning"; exit 1; }
echo "$(date) fine-tune: 4 epochs"
python -u train_refine.py training_refine $ARGS --epochs 4 2>&1 | grep -v "^I2026"
status=${PIPESTATUS[0]}
echo "$(date) finetune exit $status"
