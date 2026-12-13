#!/bin/bash
# 12-11 S-grasp round 2: Place-CarryFix-Small-Upright-V0 from carry_upright_small model_9000 (adopted 12-07 in both chains), LR 1e-5 fixed,
# in-hand > 45 deg penalty x2 (-3.0 instead of -1.5), entropy 0.005, 256 envs, action_rate -0.005, save every 50, 5 h, NaN stops it.
# Selection on the hand-off only (HYB_MODE=record): score = % of envs handed off with < 60 deg in hand, mean of seeds 42 and 7, every 500
# iterations + last (start excluded) and model_9000 itself. The best goes on to R2 / FI2 (stage_R2.sh, stage_FI2.sh) only if its score beats
# model_9000's by >= 3 points; nothing is adopted here (the chains are compared after the refits). Report experiments/2026-12-11_S2_grasp.md.
source ~/shelf_retrieval/experiments/day_1211/lib11.sh
O=$Q7/S2; mkdir -p $O/train $O/rec $O/smoke; rm -f $O/status.txt
TK=Isaac-ShelfRetrieval-Place-CarryFix-Small-Upright-V0; C0=$(cat $Q7/carry_small_hybrid.txt); LR_=$(basename $(dirname $C0)); K0=$(basename $C0 .pt | sed 's/model_//'); RN=carry_upright_small2
read HP HPL HI HA < $Q7/adopted_small.txt
log "S2 start (carry $LR_/model_$K0, LR 1e-5, in-hand penalty -3.0, 5 h)"
python -u experiments/day_1207/train_grasp_upright.py --task $TK --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_carry_upright2 \
  env.rewards.inhand_angle_over.weight=-3.0 --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/smoke/smoke.log 2>&1 || { echo "중단: smoke test 실패" > $O/status.txt; log "S2: smoke failed"; exit 1; }
H=5
python -u experiments/day_1207/train_grasp_upright.py --task $TK --num_envs 256 --seed 42 --headless --max_iterations 100000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 env.rewards.inhand_angle_over.weight=-3.0 agent.save_interval=50 agent.algorithm.entropy_coef=0.005 \
  agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00001 --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/train/train_console.log 2>&1 &
TP=$!; END=$(( $(date +%s) + H * 3600 )); WHY="wall-clock limit"; log "S2 train start (until $(date -d "+$H hours" +%H:%M))"
while kill -0 $TP 2>/dev/null; do sleep 60
  if grep -a -E "Mean reward|Mean value_function loss" $O/train/train_console.log | tail -5 | grep -q -i "nan\|inf"; then WHY="NaN/inf in the training log"; break; fi
  [ $(date +%s) -ge $END ] && break; done
if kill -0 $TP 2>/dev/null; then log "S2: stopping training ($WHY)"; kill -TERM $TP; sleep 30; kill -0 $TP 2>/dev/null && kill -KILL $TP; fi
wait $TP 2>/dev/null; RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1); log "S2 train end ($WHY; $RUN, last model_$LAST)"
[ "$WHY" != "wall-clock limit" ] && { echo "중단: $WHY" > $O/status.txt; exit 1; }
for s in 42 7; do hpgC small record $s $HI $O/rec/c${K0}_s$s.pt $C0; done
CKS=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && ($1 % 500 == 0 || $1 == last)' | sort -rn)
for k in $CKS; do for s in 42 7; do hpgC small record $s $HI $O/rec/c${k}_s$s.pt $RUN/model_$k.pt; done; done
python3 - > $O/score.txt <<PY
import glob, re, torch, collections
r = collections.defaultdict(list); b = collections.defaultdict(lambda: [0, 0, 0, 0])
for f in glob.glob("$O/rec/c*_s*.pt"):
    m = re.search(r"c(\d+)_s(\d+)\.pt$", f)
    if not m: continue
    k = int(m.group(1)); d = torch.load(f, weights_only=False); H = d["t_hand"] >= 0; ih = d["hand"][:, 3]
    r[k].append(100 * float((H & (ih < 60)).float().mean()))
    for j, (lo, hi) in enumerate(((0, 15), (15, 30), (30, 60), (60, 181))): b[k][j] += int((H & (ih >= lo) & (ih < hi)).sum())
for k, v in sorted(r.items(), key=lambda x: -sum(x[1]) / len(x[1])):
    n = max(1, sum(b[k])); print(k, round(sum(v) / len(v), 2), len(v), " ".join(f"{100 * x / n:.1f}" for x in b[k]))
PY
S0=$(awk -v k=$K0 '$1 == k {print $2}' $O/score.txt); read B SB NB REST <<< "$(awk -v k=$K0 '$1 != k && $3 == 2' $O/score.txt | head -1)"
log "S2 hand-off score (seeds 42+7, % handed off < 60 deg): model_$K0 $S0 | best model_$B $SB"
if python3 -c "import sys; sys.exit(0 if float('$SB') >= float('$S0') + 3 else 1)"; then
  echo "$RUN/model_$B.pt" > $Q7/carry_new_small.txt; echo "go: carry model_$B hand-off score $SB vs $S0 (model_$K0) -> R2 / FI2" > $O/status.txt
else echo "stop: best carry model_$B hand-off score $SB is not >= $S0 + 3 (model_$K0); R2 / FI2 not run" > $O/status.txt; fi
{ echo "# S2: small upright grasp, round 2 (2026-12-11)"; echo; echo "**Status:** $(cat $O/status.txt)"; echo
  echo "Start \`$C0\`, run \`$RUN\`, LR 1e-5, in-hand > 45° penalty -3.0, 5 h. Hand-off only evaluation (hybrid record mode), seeds 42 + 7."; echo
  echo "| checkpoint | % handed off with < 60° | seeds | in-hand 0–15 / 15–30 / 30–60 / ≥ 60 (% of hand-offs) |"; echo "|---|---|---|---|"
  awk '{printf "| model_%s | %s %% | %s | %s / %s / %s / %s |\n", $1, $2, $3, $4, $5, $6, $7}' $O/score.txt; } > experiments/2026-12-11_S2_grasp.md
log "STAGE S2 DONE ($(cat $O/status.txt))"
