#!/bin/bash
# 3-seed candidate evals (deterministic, normal starts, 256 envs), one at a time
cd ~/shelf_retrieval
R1=logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_18-11-10_place_small3ax_scratch
for ck in "$@"; do for s in 42 7 123; do
  f=experiments/small3ax/cand/$(basename $(dirname $ck))_$(basename $ck .pt)_s$s.out
  [ -s $f ] && grep -q RESULT $f && continue
  SHELF_PLACE_LOWSTART_BAND_FRAC=0 timeout 1500 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/place_rollout_3ax.py --task Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0 --checkpoint $ck --seed $s > $f 2>&1
done; done
echo CANDDONE
