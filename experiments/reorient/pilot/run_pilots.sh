#!/bin/bash
# Short pilots (80 iterations each) to choose the start: from scratch vs from V1 model_5900 (lr 2e-4 fixed, entropy 0.001).
cd ~/shelf_retrieval
COMMON="--task Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V0 --num_envs 256 --seed 42 --headless env.rewards.action_rate.weight=-0.005 agent.save_interval=40 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0002"
timeout 1500 python -u scripts/rsl_rl/train.py $COMMON --max_iterations 80 --run_name reorient_pilot_scratch > experiments/reorient/pilot/scratch.log 2>&1
timeout 1500 python -u scripts/rsl_rl/train.py $COMMON --resume --load_run 2026-11-30_20-30-00_reorient_init_v1 --checkpoint model_5900.pt --max_iterations 80 --run_name reorient_pilot_v1 > experiments/reorient/pilot/v1.log 2>&1
echo PILOTS DONE
