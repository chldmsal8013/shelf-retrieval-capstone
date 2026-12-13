#!/bin/bash
# E-small-b (user request 12-03 ~23:00), in the slot of the stopped E_small (model_200 start): small hybrid insertion fine-tune from the
# adopted model_12350 (31.2 %) on the v2 planner's cuRobo-end states (experiments/hybrid_small/record), LR 2e-5 fixed, 3 h max, otherwise as
# e_ft (lib6): held-out top 4 (seed 42) -> hybrid e2e 42 / 7 / 123 -> best -> 1001 / 2002; adopted only if the 5-seed mean > adopted (31.25).
# Run while queue.sh (pid $1) is stopped (SIGSTOP); on exit, in every case, the queue gets SIGCONT and goes on with E_large.
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
QP=$1; trap 'log "E_small_b: resuming the queue (pid $QP)"; kill -CONT $QP' EXIT
g=small; G=Small; tag=E_small_b; O=$Q6/$tag; SD=experiments/hybrid_small/record; mkdir -p $O/e2e $O/train
read AP APL AI AM < $Q6/adopted_$g.txt; XV=(); [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
LR_=$(basename $(dirname $AI)); CK=$(basename $AI)
H=$(python3 -c "print(round(min(3.0, ($(left_min) - 200) / 60), 2))")
python3 -c "import sys; sys.exit(0 if $H >= 1 else 1)" || { log "$tag: DEADLINE, < 1 h left for training, not started"; exit 1; }
TI=Isaac-ShelfRetrieval-Place-InsertFromHybrid-$G-V0; RN=insert_e_$tag
log "$tag train start (from $LR_/$CK, states $SD, planner $APL, LR 2e-5, max $H h)"
SHELF_BRIDGE_STATES=$(pwd)/$SD/train.pt python -u scripts/rsl_rl/train.py --task $TI --num_envs 256 --seed 42 --headless --max_iterations 60000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $LR_ --checkpoint $CK > $O/train/train_console.log 2>&1 &
TP=$!; sleep 1; log "train $RN pid $TP"
INS_OUT=$(pwd)/$O/train INS_TASK=$TI INS_TESTS="ro=$(pwd)/$SD/test.pt" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train/train_console.log $RN $H > $O/train/monitor_console.log 2>&1
log "train $RN done: $(tail -1 $O/train/progress.log | cut -c1-160)"
RUN=$(ls -d $LOGS/*_$RN | tail -1)
C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
log "$tag train end; held-out top 4 (seed 42): $C"
BEST=""; BM=-1
for k in $C; do
  for s in 42 7 123; do hpg6 $g hybrid $s $RUN/model_$k.pt $O/e2e/ft${k}_s$s.pt "${XV[@]}"; done
  [ -f $O/e2e/ft${k}_s123.pt ] || continue
  m=$(seated $O/e2e/ft${k}_s{42,7,123}.pt); log "$tag candidate model_$k hybrid e2e 42/7/123 mean $m %"
  if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
done
[ -n "$BEST" ] || { log "$tag: no candidate evaluated"; exit 1; }
for s in 1001 2002; do hpg6 $g hybrid $s $RUN/model_$BEST.pt $O/e2e/ft${BEST}_s$s.pt "${XV[@]}"; done
[ -f $O/e2e/ft${BEST}_s2002.pt ] || { log "$tag: best model_$BEST not confirmed on 1001/2002 (deadline)"; exit 1; }
M5=$(mean5 $O/e2e/ft$BEST)
python3 experiments/hybrid_gears/compare.py --title "$g: $tag fine-tuned model_$BEST vs adopted before ($(basename $AI), planner $APL) vs all-RL" \
  --row "$tag model_$BEST=$O/e2e/ft$BEST" --row "adopted before ($(basename $AI))=$AP" --row "all-RL=$(allrl_of $g)" --json $O/compare.json > $O/compare.md 2> $O/compare.err
echo "$RUN/model_$BEST.pt" > $O/best.txt
if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$AM') else 1)"; then
  echo "$O/e2e/ft$BEST $APL $RUN/model_$BEST.pt $M5" > $Q6/adopted_$g.txt; echo $g >> $Q6/changed_gears.txt; log "$tag ADOPTED model_$BEST: 5 seeds $M5 % > $AM %"
else log "$tag not adopted: model_$BEST 5 seeds $M5 % <= adopted $AM %"; fi
python3 experiments/day_1206/report_e_b.py $tag $g $O "$LR_/$CK" $SD "$AM" "$(basename $AI)" > /dev/null
log "STAGE E_small_b DONE"
