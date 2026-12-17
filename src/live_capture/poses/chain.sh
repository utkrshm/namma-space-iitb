#!/bin/bash
F=/home/utkarsh/final_capture; D=/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/sfm_gpu; PY=/home/utkarsh/micromamba/envs/colmap-build/bin/python
cd $D
$PY $F/recal.py > $F/recal.log 2>&1 || exit 1
grep -q RECAL_DONE $F/recal.log || exit 1
SFM_DB=$D/database_cal.db $PY $F/gpu_solve.py gp2 500000 100 CERES gponly > $F/gpu_solve.log 2>&1 || exit 1
cd /home/utkarsh/namma-space-iitb-vyas/spacegen && uv run --no-sync python $F/quick_plots.py $D/sparse_gp2/0 gp2 "calibrated focal + strict loops, BEFORE bundle adjustment" > $F/gp2_plots.log 2>&1
echo CHAIN_DONE >> $F/gp2_plots.log
