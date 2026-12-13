#!/bin/bash
# 12-01 step 1: record the reorient -> insertion hand-over states (V3 model_10600, v3sw switch = V3 range or 200-step budget),
# model_8800 carry, BASE3AX, seeds 6001-6016 (train 6001-6014, test 6015-6016; none of the eval seeds 42/7/123/1001/2002).
# Insertion during recording: model_5700 (abs frame); only the state at the switch is used.
cd ~/shelf_retrieval
V3=logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_04-20-42_reorient_v3/model_10600.pt
M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
M8800=logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
export V3 M5700 M8800
seq 6001 6016 | xargs -P ${LANES:-4} -I{} sh -c 'o=experiments/insert_mix/record/rec_s{}; [ -f $o.pt ] && exit 0;
  BASE3AX=1 RECORD_SWITCH=$o.pt TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline \
  --seed {} --num_envs 256 --carry $M8800 --after reorient_rl --reorient $V3 --insert $M5700 --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5 --out $o.pipe.pt > $o.out 2>&1'
echo "RECORD DONE $(date +%H:%M)" >> experiments/insert_mix/record/record.log
