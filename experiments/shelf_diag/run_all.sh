#!/bin/bash
# 11-27: shelf diagnosis, CarryFix policies -> bridge -> scripted insertion, 256 envs, seeds 42/7, with / without the shelf-1 ceiling
cd ~/shelf_retrieval; D=experiments/shelf_diag; L=$(pwd)/logs/rsl_rl/shelf_retrieval_ur5
one() {  # gear seed noceil
  case $1 in
    medium) T=Isaac-ShelfRetrieval-Place-CarryFix-V0; C=$L/2026-11-27_01-35-39_carryfix_medium/model_4600.pt; R=0;;
    large)  T=Isaac-ShelfRetrieval-Place-CarryFix-Large-V0; C=$L/2026-11-26_21-31-57_carryfix_large/model_5700.pt; R=0;;
    small)  T=Isaac-ShelfRetrieval-Place-CarryFix-Small-V0; C=$L/2026-11-27_10-26-51_carryfix_small/model_6500.pt; R=25;;
  esac
  tag=$1_s$2$([ "$3" = 1 ] && echo _noceil)
  env TASK=$T GEAR=keep RAMP=$R $([ "$3" = 1 ] && echo NO_CEIL=1) timeout 3600 python -u $D/pipeline_shelf.py --fk_dir scripts/pipeline \
    --seed $2 --carry $C --out $D/run_$tag.pt > $D/run_$tag.out 2>&1
}
( for g in medium large small; do one $g 42 0; one $g 42 1; done ) &
( while pgrep -f "pipeline_gear.py.*--video" >/dev/null; do sleep 30; done
  for g in medium large small; do one $g 7 0; one $g 7 1; done ) &
wait
