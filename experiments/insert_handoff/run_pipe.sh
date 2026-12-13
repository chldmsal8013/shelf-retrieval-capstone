#!/bin/bash
# usage: run_pipe.sh <scripted|handoff> <tag> "<seeds>" [insert ckpt] [lanes]   (3-axle base scene, BASE3AX=1, CarryFix3 model_8800 carry)
cd ~/shelf_retrieval
MODE=$1; TAG=$2; SEEDS=$3; INS=${4:-none}; LANES=${5:-1}
for s in $SEEDS; do echo $s; done | xargs -P $LANES -I{} sh -c "o=experiments/insert_handoff/pipeline/${TAG}_s{}; [ -f \$o.pt ] && exit 0;
  BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/shelf_diag/pipeline_shelf.py --fk_dir scripts/pipeline   --seed {} --num_envs 256 --carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt --after $MODE $( [ $INS != none ] && echo --insert $INS ) --out \$o.pt > \$o.out 2>&1"
echo "DONE $TAG $SEEDS"
