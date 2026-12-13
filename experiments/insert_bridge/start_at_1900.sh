#!/bin/bash
# Starts the InsertFromBridge-Large-V0 fine-tune at 19:00 (user schedule 11-30): no run existed yet, so --resume loads the
# init checkpoint (model_3200 widened, init_bridge.py); max 4 h by monitor_bridge.py.
cd ~/shelf_retrieval
while [ $(date +%H%M) -lt 1900 ]; do sleep 30; done
python -u scripts/rsl_rl/train.py --task Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V0 --num_envs 256 --seed 42 --headless \
  --resume --load_run 2026-11-29_17-00-00_bridge_init --checkpoint model_3200.pt --max_iterations 20000 --run_name insert_bridge_v0 \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 > experiments/insert_bridge/train_console.log 2>&1 &
TP=$!; sleep 1
nohup python -u experiments/insert_bridge/monitor_bridge.py $TP experiments/insert_bridge/train_console.log insert_bridge_v0 4.0 > experiments/insert_bridge/monitor_console.log 2>&1 &
echo "bridge train $TP monitor $! started $(date '+%m-%d %H:%M')" >> experiments/insert_bridge/pids.txt
