#!/bin/bash
# 12-01: wait for the recording -> merge -> baseline evals of model_5700 in the V1 env (both held-out sets, seed 42) -> train (max 3 h) -> post.
cd ~/shelf_retrieval; X=experiments/insert_mix; L=$X/auto.log
until grep -q "RECORD DONE" $X/record/record.log 2>/dev/null; do sleep 60; done
python $X/merge_mix.py >> $L 2>&1 || { echo "MERGE FAILED" >> $L; exit 1; }
M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
SHELF_BRIDGE_STATES=$X/record/ro_test.pt timeout 2400 python -u experiments/insert_bridge/eval_release.py --task Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V1 --ckpt $M5700 --seed 42 --num_envs 256 --out $X/smoke/m5700_v1env_ro_s42.json > $X/smoke/m5700_v1env_ro_s42.out 2>&1 &
SHELF_BRIDGE_STATES=$X/record/ro_test.pt timeout 2400 python -u experiments/insert_bridge/eval_release.py --task Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V0 --ckpt $M5700 --seed 42 --num_envs 256 --out $X/smoke/m5700_v0env_ro_s42.json > $X/smoke/m5700_v0env_ro_s42.out 2>&1 &
bash $X/start_mix.sh 3.0
echo "[$(date +%H:%M)] train started: $(tail -1 $X/pids.txt)" >> $L
wait
MON=$(tail -1 $X/pids.txt | awk '{print $5}')
bash $X/post_mix.sh $MON
echo "[$(date +%H:%M)] AUTO DONE" >> $L
