#!/bin/bash
# usage: run_evals.sh <checkpoint.pt> <tag> "<seeds>" <pregrasp_h or 0> [lanes]
# One pipeline_shelf.py process per seed -> evals/ (normal start) or pregrasp/ (scripted pre-grasp start, PREGRASP_H).
cd ~/shelf_retrieval
CK=$1; TAG=$2; SEEDS=$3; PH=$4; LANES=${5:-1}
if [ "$PH" = "0" ]; then DIR=experiments/carryfix3_large/evals; else DIR=experiments/carryfix3_large/pregrasp; fi
for s in $SEEDS; do echo $s; done | xargs -P $LANES -I{} sh -c "o=$DIR/eval_${TAG}_s{}; [ -f \$o.pt ] && exit 0;
  PREGRASP_H=$PH TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/shelf_diag/pipeline_shelf.py --fk_dir scripts/pipeline \
  --seed {} --num_envs 256 --carry $CK --out \$o.pt > \$o.out 2>&1"
echo "DONE $TAG $SEEDS ph $PH"
