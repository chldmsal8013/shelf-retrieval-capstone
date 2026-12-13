#!/bin/bash
# 12-03 helpers (one sim at a time). Sourced by experiments/day_1203/stage_*.sh after day_1202/lib_serial.sh.
source ~/shelf_retrieval/experiments/day_1202/lib_serial.sh
cd ~/shelf_retrieval; NL=experiments/day_1203/queue.log
M8800=$LOGS/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
M9200=$LOGS/2026-12-02_14-36-46_insert_hybrid/model_9200.pt
MED_RO=$LOGS/2026-12-01_16-12-20_reorient_medium/model_14100.pt
MED_INS=$LOGS/2026-12-01_20-40-21_insert_medium/model_8800.pt
ROARGS="--ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5"

# hpg <gear> <mode hybrid|record|rlonly> <seed> <insert ckpt> <out.pt> [VAR=val ...] [-- extra pipe args]
# hybrid / record: planner v2 (HYB_PLANNER=v2, HYB_GEAR=<gear>), speed x0.5, diag on, the gear's carry policy, base shifted to the
# gear's axle, small: 0.5 s opening ramp. rlonly: the gear's all-RL chain (Reorient + insertion) with the same metrics.
hpg() { local g=$1 M=$2 S=$3 I=$4 O=$5; shift 5; [ -f $O ] && return; local T C R="" EV=() X=()
  read T C <<< "$(carry_of $g)"; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do EV+=("$1"); shift; done; [ "$1" = "--" ] && shift; X=("$@")
  local A="--after bridge_rl --joint_steps 0"
  if [ $M = rlonly ]; then local RO; RO=$(ro_of $g); A="--after reorient_rl --reorient $RO $ROARGS"; fi
  env $R HYB_PLANNER=v2 HYB_GEAR=$g HYB_MODE=$M HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "${EV[@]}" \
    timeout 3000 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline --seed $S --num_envs 256 --carry $C --insert $I --headless $A "${X[@]}" \
    --out $O > ${O%.pt}.out 2>&1; }
ro_of() { case $1 in large) echo $V3;; medium) echo $MED_RO;; small) cat experiments/gear_small/reorient_best.txt;; esac; }
ins_allrl_of() { case $1 in large) echo $M5700;; medium) echo $MED_INS;; small) cat experiments/gear_small/insert_best.txt;; esac; }
seated() { python3 -c "
import torch, sys
v = [float(torch.load(f, weights_only=False)['seated'].float().mean()) * 100 for f in sys.argv[1:]]
print(round(sum(v) / len(v), 2))" "$@"; }

# train_insert_from <task> <run name> <hours> <out dir> <train states> <test states> <load_run> <checkpoint>: as train_insert (LR 5e-5
# fixed, entropy 0.001, 256 envs, action_rate -0.005, save every 50, serial monitor with post-run evals every 500) from any run.
train_insert_from() { local T=$1 RN=$2 H=$3 O=$4 TR=$5 TE=$6 LR_=$7 CK=$8; mkdir -p $O
  SHELF_BRIDGE_STATES=$TR python -u scripts/rsl_rl/train.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 30000 --run_name $RN \
    env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00005 \
    --resume --load_run $LR_ --checkpoint $CK > $O/train_console.log 2>&1 &
  local TP=$!; sleep 1; log "train $RN pid $TP ($T from $LR_/$CK, max $H h)"
  INS_OUT=$(pwd)/$O INS_TASK=$T INS_TESTS="ro=$TE" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train_console.log $RN $H > $O/monitor_console.log 2>&1
  log "train $RN done: $(tail -1 $O/progress.log | cut -c1-160)"; }

# hybrid_gear <gear> <Gear>: the full medium / small hybrid item (user 12-02 22:50 items 2 / 3)
hybrid_gear() { local g=$1 G=$2 R=experiments/hybrid_$1; mkdir -p $R/record $R/e2e $R/train
  local INS0; INS0=$(ins_allrl_of $g)
  [ -f "$INS0" ] || { log "$g hybrid: no insertion policy ($INS0), skipped"; return 1; }
  log "$g hybrid: carry $(carry_of $g | cut -d' ' -f2) | insertion start point $INS0"
  # a. cuRobo end states on training seeds only (9001-9010 train, 9011-9012 test)
  for s in $(seq 9001 9012); do
    hpg $g hybrid $s $INS0 $R/record/pipe_s$s.pt RECORD_BRIDGE=$R/record/rec_s$s.pt
    echo "[$(date '+%m-%d %H:%M')] seed $s: $(grep -h '^RECORDED\|^RESULT seated\|^HYBRID mode' $R/record/pipe_s$s.out | cut -c1-110 | tr '\n' ' ')" >> $R/record/record.log
  done
  python experiments/hybrid_gears/merge.py $R/record >> $NL 2>&1
  python experiments/hybrid_gears/dist.py $g > $R/dist.md 2> $R/dist.err
  log "$g hybrid: cuRobo end states merged, distribution -> $R/dist.md; record seeds: $(grep -c . $R/record/record.log) lines"
  # b. fine-tune the gear's insertion policy from those states (4 h)
  local TI=Isaac-ShelfRetrieval-Place-InsertFromHybrid-$G-V0 LR_=$(basename $(dirname $INS0)) CK=$(basename $INS0)
  SM=experiments/day_1203/smoke; mkdir -p $SM
  SHELF_BRIDGE_STATES=$(pwd)/$R/record/train.pt python -u scripts/rsl_rl/train.py --task $TI --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_hyb_$g \
    --resume --load_run $LR_ --checkpoint $CK > $SM/hyb_$g.log 2>&1 || { log "$g hybrid: smoke test failed (see $SM/hyb_$g.log), stopped"; return 1; }
  train_insert_from $TI insert_hybrid_$g 4 $R/train $(pwd)/$R/record/train.pt $(pwd)/$R/record/test.pt $LR_ $CK
  local RUN=$(ls -d $LOGS/*_insert_hybrid_$g | tail -1)
  local C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$R/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
  log "$g hybrid: held-out top 4 (seed 42): $C"
  # c. candidates on hybrid end to end, seeds 42 / 7 / 123 -> best -> 1001 / 2002
  local BEST="" BM=-1
  for k in $C; do
    for s in 42 7 123; do hpg $g hybrid $s $RUN/model_$k.pt $R/e2e/ft${k}_s$s.pt; done
    local m=$(seated $R/e2e/ft${k}_s42.pt $R/e2e/ft${k}_s7.pt $R/e2e/ft${k}_s123.pt); log "$g candidate model_$k hybrid e2e 42/7/123 mean $m %"
    if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
  done
  echo "$RUN/model_$BEST.pt" > $R/best.txt; log "$g hybrid best model_$BEST ($BM %)"
  for s in 1001 2002; do hpg $g hybrid $s $RUN/model_$BEST.pt $R/e2e/ft${BEST}_s$s.pt; done
  for s in 42 7 123; do hpg $g hybrid $s $INS0 $R/e2e/base_s$s.pt; done   # hybrid with the un-fine-tuned insertion (context, 3 seeds)
  for s in 42 7 123 1001 2002; do hpg $g rlonly $s $INS0 $R/e2e/rlonly_s$s.pt; done   # all-RL, same metrics, 5 seeds
  python3 experiments/hybrid_gears/compare.py --title "$g: hybrid (planner v2, fine-tuned insertion) vs all-RL" \
    --row "hybrid v2 + fine-tuned model_$BEST=$R/e2e/ft$BEST" --row "all-RL=$R/e2e/rlonly" --json $R/compare.json > $R/compare.md 2> $R/compare.err
  python3 experiments/hybrid_gears/compare.py --title "$g: hybrid with the un-fine-tuned insertion, seeds 42 / 7 / 123 (context)" --seeds 42 7 123 \
    --row "hybrid v2 + fine-tuned model_$BEST=$R/e2e/ft$BEST" --row "hybrid v2 + $(basename $INS0)=$R/e2e/base" --row "all-RL=$R/e2e/rlonly" >> $R/compare.md 2>> $R/compare.err
  log "$g 5 seeds: hybrid ft model_$BEST $(seated $R/e2e/ft${BEST}_s{42,7,123,1001,2002}.pt) % | all-RL $(seated $R/e2e/rlonly_s{42,7,123,1001,2002}.pt) % -> $R/compare.md"; }
