#!/bin/bash
# 12-01: Place-InsertFromBridge-Large-V2 fine-tune from model_5700 (user: "model_5700 파인튜닝 진행해줘, 최대 3시간").
# Fixed LR 5e-5 (lower than V0's adaptive 1e-3 start, to keep the bridge-end skill), entropy 0.001, 256 envs, action_rate -0.005.
cd ~/shelf_retrieval
X=experiments/insert_mix
python -u scripts/rsl_rl/train.py --task Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V2 --num_envs 256 --seed 42 --headless \
  --resume --load_run 2026-11-30_13-55-08_insert_bridge_v0 --checkpoint model_5700.pt --max_iterations 20000 --run_name insert_mix_v2 \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00005 \
  > $X/train_console.log 2>&1 &
TP=$!; sleep 1
nohup python -u $X/monitor_mix.py $TP $X/train_console.log insert_mix_v2 ${1:-3.0} > $X/monitor_console.log 2>&1 &
echo "mix train $TP monitor $! started $(date '+%m-%d %H:%M')" >> $X/pids.txt
