#!/bin/bash
# 12-01: large all-RL video, best combination so far: CarryFix3 model_8800 (grasp + carry) -> Reorient V3 model_10600 (V3-range switch
# or 200-step budget) -> InsertFromBridge model_5700 (auto release). Seed 42, 256 envs (same run as the 5-seed evaluation), 8 candidate
# envs rendered (4 seated + 4 "held >= 30 deg, upright but handed over far from the axle" in the earlier seed-42 run); the 4 tiles are
# picked from THIS run's outcomes (pipe_reorient.py --video_allrl). Wide camera for grasp + carry, close-up on the axle after the hand-off.
cd ~/shelf_retrieval
WAITPID=$1; while [ -n "$WAITPID" ] && kill -0 $WAITPID 2>/dev/null; do sleep 30; done
OD=final_videos/allrl_large
BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 7200 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline \
  --seed 42 --num_envs 256 --carry logs/rsl_rl/shelf_retrieval_ur5/2026-11-28_16-59-28_carryfix3_large/model_8800.pt --after reorient_rl \
  --reorient logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_04-20-42_reorient_v3/model_10600.pt --insert logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt \
  --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5 \
  --video $OD/allrl_large_seed42.mp4 --video_allrl --video_every 2 --show 1 3 7 11 0 18 22 24 \
  --eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40 \
  --label "large 전체 RL: model_8800 → Reorient V3 → InsertFromBridge model_5700  |  5시드 성공률 45.0 %  |  seed 42" \
  --out $OD/allrl_large_seed42.pt > $OD/make_video.out 2>&1
grep "^VIDEO\|^RESULT seated" $OD/make_video.out > $OD/video.log; echo "VIDEO DONE $(date +%H:%M)" >> $OD/video.log
