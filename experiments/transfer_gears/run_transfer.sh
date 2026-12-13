#!/bin/bash
# 12-01 step 2 (no training): medium CarryFix model_4600 / small CarryFix-Small model_6500 -> LARGE Reorient V3 model_10600 -> LARGE
# InsertFromBridge model_5700, auto release. 3-axle base shifted so the gear's own axle is at the carry target (BASE3AX_AXLE).
# Small: release opening ramp 25 steps (0.5 s) from 0.63 as its env. Hand-over v3sw (V3 range or 200-step budget). 256 envs x seeds 42/7/123.
cd ~/shelf_retrieval
WAITPID=$1; while [ -n "$WAITPID" ] && kill -0 $WAITPID 2>/dev/null; do sleep 30; done
OD=experiments/transfer_gears/runs; mkdir -p $OD
export OD V3=logs/rsl_rl/shelf_retrieval_ur5/2026-12-01_04-20-42_reorient_v3/model_10600.pt M5700=logs/rsl_rl/shelf_retrieval_ur5/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
one() { g=$1; s=$2; o=$OD/${g}_s$s; [ -f $o.pt ] && return
  case $g in
    medium) T=Isaac-ShelfRetrieval-Place-CarryFix-V0; C=logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_01-35-39_carryfix_medium/model_4600.pt; R="";;
    small)  T=Isaac-ShelfRetrieval-Place-CarryFix-Small-V0; C=logs/rsl_rl/shelf_retrieval_ur5/2026-11-27_10-26-51_carryfix_small/model_6500.pt; R="RAMP=25 RAMP_FROM=0.63";;
  esac
  env $R BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep timeout 3000 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline \
    --seed $s --num_envs 256 --carry $C --after reorient_rl --reorient $V3 --insert $M5700 --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5 \
    --out $o.pt > $o.out 2>&1; }
export -f one
for g in medium small; do for s in 42 7 123; do echo "$g $s"; done; done | xargs -P 3 -L 1 bash -c 'one $0 $1'
python experiments/transfer_gears/stages.py > experiments/transfer_gears/stages.md 2>&1
echo "TRANSFER DONE $(date +%H:%M)" >> experiments/transfer_gears/run.log
