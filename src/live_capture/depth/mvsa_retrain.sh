#!/bin/bash
# MVSA depth -> fusion (DA2 fallback, SILICA on glass) -> mesh, and resume the splat from the saved checkpoint
F=/home/utkarsh/final_capture; S=/home/utkarsh/namma-space-iitb-vyas/spacegen; PY=$S/.venv/bin/python
/home/utkarsh/utkarsh-r2-submission/.venv/bin/python -u $F/fusion/mvsa.py > $F/fusion/mvsa.log 2>&1; status=$?; echo "$(date) mvsa exit $status"; [ $status -eq 0 ] || exit 1
cd $S && source scripts/env.sh >/dev/null 2>&1; export PATH=$S/.venv/bin:$PATH
$PY -u $F/fusion/fuse_mvsa.py > $F/fusion/fuse_mvsa.log 2>&1; status=$?; echo "$(date) fusion exit $status"; [ $status -eq 0 ] || exit 1
nohup sh -c "$PY -u $F/mesh/mesh_mvsa.py > $F/mesh/mesh_mvsa.log 2>&1 && $PY -u $F/mesh/why_mvsa.py > $F/mesh/why_mvsa.log 2>&1" >/dev/null 2>&1 &
cd $F/splat && $PY -u prepare_mvsa.py > prepare_mvsa.log 2>&1; status=$?; echo "$(date) prepare exit $status"; [ $status -eq 0 ] || exit 1
DEPTH_DIR=depth_mvsa PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u train_fast.py training_mvsa --epochs 10 --batch 4 --packed --workers 10 --cap 8000000 --relocate-epochs 0 --schedule 1,0.5,0.5,1,1,1,1,1,1,1 >> training_mvsa.log 2>&1
status=$?; echo "$(date) training exit $status"
