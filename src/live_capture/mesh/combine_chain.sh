#!/bin/bash
M=/home/utkarsh/final_capture/mesh; cd /home/utkarsh/namma-space-iitb-vyas/spacegen
nice -n 10 uv run --no-sync python $M/combine.py $M/t3_current/mesh_2m.ply $M/mvsa/mesh_2m.ply $M/combined/mesh_2m.ply 0.35 2>&1 | grep -v "^I2026"
nice -n 10 uv run --no-sync python /home/utkarsh/final_capture/floorfix/walkpath_fx.py $M/combined/mesh_2m.ply 2>&1 | grep -v "^I2026" | tail -1
nice -n 10 uv run --no-sync python $M/coverage.py $M/mvsa/mesh_2m.ply $M/combined/mesh_2m.ply 2>&1 | grep -v "^I2026" | tail -1
echo COMBINE_DONE
