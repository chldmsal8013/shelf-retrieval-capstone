#!/bin/bash
# Reorient-FromHandoff-Large-V3 training (12-01): resumes from the last V2 checkpoint after V2 stops; success range from the
# InsertFromBridge tolerance study (REORIENT_V3_REGION). Monitor evals use the V3 env (RO_TASK) and write to reorient/v3 (RO_OUT).
cd ~/shelf_retrieval
CF4MON=$1; INIT=${2:-scratch}
while kill -0 $CF4MON 2>/dev/null; do sleep 30; done
R=experiments/reorient; mkdir -p $R/v3; LASTCK=$(ls logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_01-48-32_reorient_v2/model_*.pt | sort -V | tail -1 | xargs basename); export RO_OUT=$(pwd)/$R/v3 RO_TASK=Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V3
COMMON="--task Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V3 --num_envs 256 --seed 42 --headless --max_iterations 30000 --run_name reorient_v3 \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0002"
if [ "$INIT" = v1 ]; then
  python -u scripts/rsl_rl/train.py $COMMON --resume --load_run 2026-12-01_01-48-32_reorient_v2 --checkpoint $LASTCK > $R/v3/train_console.log 2>&1 &
else
  python -u scripts/rsl_rl/train.py $COMMON > $R/v3/train_console.log 2>&1 &
fi
TP=$!; sleep 1
nohup python -u $R/monitor_ro.py $TP $R/v3/train_console.log reorient_v3 ${3:-4.0} > $R/v3/monitor_console.log 2>&1 &
echo "reorient train $TP monitor $! init $INIT started $(date '+%m-%d %H:%M')" >> $R/pids.txt
