#!/bin/bash
# D5 (user item 5): all-RL failures per stage (table only, no training) -> experiments/<date>_allrl_failure_stages.md. Then, if time is left,
# one fine-tune of the largest stage. Preview (12-03 20:25): the insertion stage is the largest class for all gears, largest for large
# (39.8 % of episodes, 72 % of failures; 36.5 of the 39.8 points after a Reorient step-budget hand-over). Fine-tune: large all-RL insertion
# model_5700 (Place-InsertFromBridge-Large-V0, absolute frame as the chain) on Reorient V3 hand-over states only (insert_mix/record/ro_train.pt,
# held-out ro_test.pt), LR 2e-5 fixed (12-01 mix run at 1e-4 collapsed at it 6000-6700; its notes suggested a lower LR), 4 h max.
# Selection as the E stages but end to end on the all-RL chain (hpg rlonly with the candidate insertion); adopted only if the 5-seed
# mean > 45.0 %.
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
trap 'log "== stage_F (final table / videos) start"; bash $Q6/stage_F.sh > $Q6/stage_F.console 2>&1; log "== stage_F end (exit $?)"' EXIT  # F runs after D5 in every case
O=$Q6/D5; mkdir -p $O/e2e
python3 experiments/day_1206/diag_allrl.py $O/diag.md --json $O/diag.json > /dev/null
python3 - <<PY
import datetime
s = open("$O/diag.md").read()
open(f"experiments/{datetime.date.today().isoformat()}_allrl_failure_stages.md", "w").write(
    f"# All-RL failures by stage, large / medium / small ({datetime.date.today().isoformat()})\n\nUser item 5 (12-03 plan): table only. "
    "Script \`experiments/day_1206/diag_allrl.py\` (class definitions in its docstring).\n\n" + s)
PY
log "D5 failure table -> experiments/$(date +%F)_allrl_failure_stages.md"
H=$(python3 -c "print(round(min(4.0, ($(left_min) - 240) / 60), 2))")
python3 -c "import sys; sys.exit(0 if $H >= 1.5 else 1)" || { log "D5: not enough time left for the fine-tune ($H h), table only"; log "STAGE D5 DONE"; exit 0; }
T=Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V0; RN=insert_d5_large_ro; TR=$(pwd)/experiments/insert_mix/record/ro_train.pt; TE=$(pwd)/experiments/insert_mix/record/ro_test.pt
mkdir -p $O/train; log "D5 train start (model_5700 on V3 hand-overs, LR 2e-5, max $H h)"
SHELF_BRIDGE_STATES=$TR python -u scripts/rsl_rl/train.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 30000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $INSRUN --checkpoint $INSCK > $O/train/train_console.log 2>&1 &
TP=$!; sleep 1; log "train $RN pid $TP"
INS_OUT=$(pwd)/$O/train INS_TASK=$T INS_TESTS="ro=$TE" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train/train_console.log $RN $H > $O/train/monitor_console.log 2>&1
RUN=$(ls -d $LOGS/*_$RN | tail -1)
C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
log "D5 train end; held-out top 4 (seed 42): $C"
BEST=""; BM=-1
for k in $C; do
  for s in 42 7 123; do hpg6 large rlonly $s $RUN/model_$k.pt $O/e2e/ft${k}_s$s.pt; done
  [ -f $O/e2e/ft${k}_s123.pt ] || continue
  m=$(seated $O/e2e/ft${k}_s{42,7,123}.pt); log "D5 candidate model_$k all-RL e2e 42/7/123 mean $m %"
  if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
done
[ -n "$BEST" ] && for s in 1001 2002; do hpg6 large rlonly $s $RUN/model_$BEST.pt $O/e2e/ft${BEST}_s$s.pt; done
if [ -n "$BEST" ] && [ -f $O/e2e/ft${BEST}_s2002.pt ]; then
  M5=$(mean5 $O/e2e/ft$BEST); A0=$(mean5 experiments/hybrid_ft/e2e/rlonly)
  python3 experiments/hybrid_gears/compare.py --title "large all-RL: insertion fine-tuned on V3 hand-overs (model_$BEST) vs model_5700" \
    --row "all-RL + model_$BEST=$O/e2e/ft$BEST" --row "all-RL + model_5700=experiments/hybrid_ft/e2e/rlonly" --json $O/compare.json > $O/compare.md 2> $O/compare.err
  echo "$RUN/model_$BEST.pt" > $O/best.txt
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then echo "$O/e2e/ft$BEST $RUN/model_$BEST.pt $M5" > $Q6/adopted_allrl_large.txt; echo allrl_large >> $Q6/changed_gears.txt; log "D5 ADOPTED model_$BEST: all-RL large 5 seeds $M5 % > $A0 %"
  else log "D5 not adopted: model_$BEST 5 seeds $M5 % <= $A0 %"; fi
  python3 - <<PY
import datetime, os
f = f"experiments/{datetime.date.today().isoformat()}_D5_allrl_large_insert_ft.md"
open(f, "w").write(f"# D5: large all-RL insertion fine-tune on Reorient V3 hand-overs ({datetime.date.today().isoformat()})\n\n"
  "Largest failure stage in the all-RL table = insertion (large: 39.8 % of episodes). model_5700 (InsertFromBridge-Large-V0) resumed on "
  "insert_mix/record/ro_train.pt only, LR 2e-5 fixed, 4 h max; selection: held-out ro_test top 4 (seed 42) -> all-RL e2e 42/7/123 -> best -> 1001/2002.\n\n"
  "Held-out post-run evals: \`$O/train/evals\`; selection log: \`experiments/day_1206/queue.log\` (D5 lines).\n\n" + open("$O/compare.md").read())
print(f)
PY
fi
log "STAGE D5 DONE"
