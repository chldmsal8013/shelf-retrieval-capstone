#!/bin/bash
# model_5700 (InsertFromBridge) on perturbed start-state files, 256 envs, 2 at a time (Reorient training alongside).
# Order (12-01): wide conditions on seed 42 first (needed for the V3 range), then seed 7 for every condition.
cd ~/shelf_retrieval
T=experiments/reorient/tolerance; M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
mkdir -p $T/evals
WIDE="tilt20 tilt30 tilt45 xy12 xy20 xy30 z+6 z-6 z-8 z-10"
{ for n in $WIDE; do echo "$n 42"; done; for f in $T/perturbed/*.pt; do echo "$(basename $f .pt) 7"; done; } | xargs -P 2 -L 1 bash -c \
  'o='$T'/evals/$0_s$1; [ -f $o.json ] || SHELF_BRIDGE_STATES='$T'/perturbed/$0.pt timeout 2400 python -u experiments/insert_bridge/eval_release.py --ckpt '$M5700' --seed $1 --num_envs 256 --out $o.json > $o.out 2>&1'
echo "TOL DONE $(date +%H:%M)" >> $T/run_tol.log
