#!/bin/bash
# 11-27: robustness sweep, 3 gears x 2 seeds (seeds in parallel), both controllers,
# in-hand tilt 0/10/20/30/45/60 deg + axle-position error 1/2/3/5 mm (0 mm = the tilt-0 run)
cd ~/shelf_retrieval; D=experiments/insert_robustness
for s in 42 7; do
  ( for g in medium large small; do
      timeout 5400 python -u $D/robust_eval.py --gear $g --seed $s --out $D/res_${g}_s${s}.json > $D/res_${g}_s${s}.out 2>&1
    done ) &
done; wait
