#!/bin/bash
# 11-27: small full-pipeline clips, model_6500, seed 42, 256 envs, release ramp 25 steps; envs picked from per_env_6500_s42_ramp.pt
cd ~/shelf_retrieval
CK=$(pwd)/logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_6500.pt
run() { TASK=Isaac-ShelfRetrieval-Place-CarryFix-Small-V0 GEAR=keep RAMP=25 python -u experiments/small_carry/diag/pipeline_gear.py \
  --fk_dir /tmp/claude-1000/-home-choi-shelf-retrieval/74e8f74f-faef-46f9-870c-261d55e3ec15/scratchpad/pipe_fk --seed 42 --num_envs 256 --carry $CK \
  --eye -0.5 0.2 1.2 --lookat 0.45 0.3 0.3 "$@"; }  # the default eye sits inside a neighbouring env's shelf at 256 envs
run --show 45 15 41 9 --label "small CarryFix model_6500 -> bridge -> scripted insert (seed 42, envs 45 15 41 9)" \
  --video final_videos/small_carry/1_SUCCESS_pipeline_small_carryfix_model6500_envs45-15-41-9_seed42.mp4 --out experiments/small_carry/video/v1.pt > experiments/small_carry/video/v1.out 2>&1
run --show 16 7 2 1 --label "small CarryFix model_6500: failures (seed 42, envs 16 7 2 1)" \
  --video final_videos/small_carry/2_FAIL_pipeline_small_carryfix_model6500_envs16-7-2-1_seed42.mp4 --out experiments/small_carry/video/v2.pt > experiments/small_carry/video/v2.out 2>&1
