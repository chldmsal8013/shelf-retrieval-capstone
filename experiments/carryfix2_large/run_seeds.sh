#!/bin/bash
# 3-seed selection evals (seeds 7, 123; seed 42 comes from the monitor). One process per (checkpoint, seed), 3 lanes.
cd ~/shelf_retrieval
RD=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_carryfix2_large | tail -1)
for k in ${CKS:-8200 8300 6400 8100 5700}; do for s in ${SEEDS:-7 123}; do echo "$k $s"; done; done | \
xargs -P ${LANES:-3} -n 2 sh -c 'o=experiments/carryfix2_large/evals/eval_$0_s$1; [ -f $o.pt ] && exit 0;
  TASK=Isaac-ShelfRetrieval-Place-CarryFix2-Large-V0 GEAR=keep timeout 3000 python -u experiments/shelf_diag/pipeline_shelf.py --fk_dir scripts/pipeline \
  --seed $1 --num_envs 256 --carry '"$RD"'/model_$0.pt --out $o.pt > $o.out 2>&1'
echo SEEDS DONE
