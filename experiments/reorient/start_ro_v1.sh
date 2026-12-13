#!/bin/bash
# Reorient-FromHandoff-Large-V1 training (11-30): starts when the CarryFix4 monitor (PID $1) exits, i.e. right after CarryFix4 training
# stops (its post-run evals run alongside). Max 5 h (monitor_ro.py). Low LR (2e-4 fixed) and entropy (0.001) to reduce checkpoint
# swings; held-out eval every 100 iterations. INIT: "scratch" or "v1" (see experiments/2026-11-30_reorient.md for the choice).
cd ~/shelf_retrieval
CF4MON=$1; INIT=${2:-scratch}
while kill -0 $CF4MON 2>/dev/null; do sleep 30; done
R=experiments/reorient
COMMON="--task Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V1 --num_envs 256 --seed 42 --headless --max_iterations 30000 --run_name reorient_v1 \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0002"
if [ "$INIT" = v1 ]; then
  python -u scripts/rsl_rl/train.py $COMMON --resume --load_run 2026-11-30_20-30-00_reorient_init_v1 --checkpoint model_5900.pt > $R/train_console_v1.log 2>&1 &
else
  python -u scripts/rsl_rl/train.py $COMMON > $R/train_console_v1.log 2>&1 &
fi
TP=$!; sleep 1
nohup python -u $R/monitor_ro.py $TP $R/train_console_v1.log reorient_v1 ${3:-4.0} > $R/monitor_console_v1.log 2>&1 &
echo "reorient train $TP monitor $! init $INIT started $(date '+%m-%d %H:%M')" >> $R/pids.txt
