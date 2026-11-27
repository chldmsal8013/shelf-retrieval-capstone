#!/bin/bash
# seed-42 sweep of the 25-step checkpoints of the first run, 2 at a time
cd ~/shelf_retrieval
ev() { SHELF_PLACE_LOWSTART_BAND_FRAC=0 timeout 1500 python -u /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/place_rollout_3ax.py --task Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0 --checkpoint logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_18-11-10_place_small3ax_scratch/model_$1.pt --seed 42 > experiments/small3ax/cand/sweep_model$1_s42.out 2>&1; }
set -- 150 175 225 250 275 325 350 375 425 450 475
while [ $# -gt 0 ]; do ev $1 & a=$!; shift; [ $# -gt 0 ] && { ev $1; shift; }; wait $a; done
echo SWEEPDONE
