#!/bin/bash
F=/home/utkarsh/final_capture; D=/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/sfm_gpu; PY=/home/utkarsh/micromamba/envs/colmap-build/bin/python
cd $D
OMP_NUM_THREADS=1 $PY $F/rel_rot.py > $F/rot.log 2>&1 || exit 1
cd /home/utkarsh/namma-space-iitb-vyas/spacegen
uv run --no-sync python $F/rot_filter.py >> $F/rot.log 2>&1 || exit 1
grep -q ROTFILTER_DONE $F/rot.log || exit 1
cd $D
cp $F/gpu_solve.log $F/gpu_solve_gp4.log
SFM_DB=$D/database_rot.db $PY $F/gpu_solve.py gp5 500000 400 CERES gponly > $F/gpu_solve.log 2>&1 || exit 1
cd /home/utkarsh/namma-space-iitb-vyas/spacegen
uv run --no-sync python $F/quick_plots.py $D/sparse_gp5/0 gp5 "false far-apart matches removed by rotation check, BEFORE bundle adjustment" > $F/gp5_plots.log 2>&1
uv run --no-sync python $F/stairs.py $D/sparse_gp5/0 >> $F/gp5_plots.log 2>&1
echo CHAIN_DONE >> $F/gp5_plots.log
