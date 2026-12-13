#!/bin/bash
# 11-27: scripted vertical grasp in shelf 1, 3 gears, with / without the shelf-1 ceiling, seed 42, 256 envs
cd ~/shelf_retrieval; D=experiments/shelf_diag
for g in medium large small; do for nc in 0 1; do
  tag=${g}_s42$([ $nc = 1 ] && echo _noceil)
  env $([ $nc = 1 ] && echo NO_CEIL=1) timeout 1800 python -u $D/vgrasp.py --gear $g --seed 42 --out $D/vg_$tag.json > $D/vg_$tag.out 2>&1
done; done
