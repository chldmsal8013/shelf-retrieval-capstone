#!/bin/bash
# 12-02 hybrid insertion fine-tune, step 1: cuRobo end states (end of path + settle = pipe's bridge end, RECORD_BRIDGE) on training
# seeds only (9001-9010 train, 9011-9012 test; evaluation seeds 42/7/123/1001/2002 never used). One sim at a time.
cd ~/shelf_retrieval; D=experiments/hybrid_ft/record; LOGS=logs/rsl_rl/shelf_retrieval_ur5
for s in $(seq 9001 9012); do
  [ -f $D/rec_s$s.pt ] && continue
  env HYB_MODE=hybrid HYB_SPEED=0.5 HYB_NO_DIAG=0 RECORD_BRIDGE=$D/rec_s$s.pt BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep \
    timeout 2400 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline --seed $s --num_envs 256 \
    --carry $LOGS/2026-11-28_16-59-28_carryfix3_large/model_8800.pt --insert $LOGS/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt \
    --after bridge_rl --joint_steps 0 --headless --out $D/pipe_s$s.pt > $D/pipe_s$s.out 2>&1
  echo "[$(date '+%m-%d %H:%M')] seed $s: $(grep -h '^RECORDED\|^RESULT seated' $D/pipe_s$s.out | cut -c1-90 | tr '\n' ' ')" >> $D/record.log
done
echo "[$(date '+%m-%d %H:%M')] RECORD DONE" >> $D/record.log
