#!/bin/bash
# Step 1: record bridge-end states: CarryFix3 model_8800 carry -> scripted bridge (normal pipeline run, --after scripted,
# RECORD_BRIDGE on, BASE3AX scene), seeds 5001-5016 (train 5001-5014, test 5015-5016; none of the eval seeds 42/7/123/1001/2002).
cd ~/shelf_retrieval
seq 5001 5016 | xargs -P ${LANES:-4} -I{} sh -c 'o=experiments/insert_bridge/record/rec_s{}; [ -f $o.pt ] && exit 0;
  BASE3AX=1 RECORD_BRIDGE=$o.pt TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/shelf_diag/pipeline_shelf.py --fk_dir scripts/pipeline   --seed {} --num_envs 256 --carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt --after scripted --out $o.pipe.pt > $o.out 2>&1'
echo RECORD DONE
