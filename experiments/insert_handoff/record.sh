#!/bin/bash
# Step 1: record hand-off states from CarryFix3 model_8800 (normal pipeline run, RECORD_HANDOFF on), seeds 3001-3016.
cd ~/shelf_retrieval
seq 3001 3016 | xargs -P ${LANES:-4} -I{} sh -c 'o=experiments/insert_handoff/record/rec_s{}; [ -f $o.pt ] && exit 0;
  RECORD_HANDOFF=$o.pt TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/shelf_diag/pipeline_shelf.py --fk_dir scripts/pipeline   --seed {} --num_envs 256 --carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt --out $o.pipe.pt > $o.out 2>&1'
echo RECORD DONE
