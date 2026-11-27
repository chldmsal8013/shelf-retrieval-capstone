#!/bin/bash
# 11-27: candidate selection, seeds 7 / 123 (seed 42 from the monitor), release ramp 25 steps
cd ~/shelf_retrieval
for k in 6200 5700 6100 6500 6000; do for s in 7 123; do
  TASK=Isaac-ShelfRetrieval-Place-CarryFix-Small-V0 GEAR=keep RAMP=25 timeout 2400 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipeline_gear.py --fk_dir /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipe_fk --seed $s --carry $(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_$k.pt > experiments/small_carry/cand/eval_${k}_s${s}.out 2>&1
done; done
