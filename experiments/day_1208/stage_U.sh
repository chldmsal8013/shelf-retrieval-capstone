#!/bin/bash
# 12-07 evening (user: next training, 1st priority): upright grasp (the S-grasp recipe) for one gear. usage: stage_U.sh <medium|large>
# Env Place-CarryFix-Medium-Upright-V0 / Place-CarryFix3-Large-Upright-V0 (config/ur5/grasp_upright_ml_env_cfg.py), resumed from the gear's
# carry checkpoint, LR 2e-5 fixed, entropy 0.005, 256 envs, action_rate -0.005, save every 50, 4 h (NaN stops it).
# Candidates (start checkpoint excluded): every 500 iterations + the last, hand-off only (HYB_MODE=record, seed 42), score = % of envs
# handed off with the gear < 60 deg in hand; top 2 -> e2e 42 / 7 / 123 in BOTH chains (all-RL: Reorient + adopted all-RL insertion;
# hybrid: adopted planner + insertion) -> per chain the best -> 1001 / 2002; per chain adopted only if its 5-seed mean is higher.
# Report experiments/2026-12-08_U_<gear>.md.
source ~/shelf_retrieval/experiments/day_1208/lib10.sh
g=$1; O=$Q7/U_$g; mkdir -p $O/train $O/rec $O/e2e $O/smoke; rm -f $O/status.txt
case $g in
  medium) TK=Isaac-ShelfRetrieval-Place-CarryFix-Medium-Upright-V0; LR_=2026-11-27_01-35-39_carryfix_medium; K0=4600;;
  large)  TK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-Upright-V0; LR_=2026-11-28_16-59-28_carryfix3_large; K0=8800;;
  *) echo "usage: stage_U.sh <medium|large>"; exit 2;; esac
C0=$LOGS/$LR_/model_$K0.pt; RN=carry_upright_$g; H=4
read HP HPL HI HA < $Q7/adopted_$g.txt; RP=$(cur_allrl $g); RI=$(cur_allrl_ins $g); RA=$(mean5 $RP)
HX=(); [ "$HPL" = v1f ] && HX=(V2_V1FIRST=1)
echo "$C0 $HP $HI $HA $RP $RI $RA $HPL" > $O/start.txt
rep() { python3 experiments/day_1208/report_U.py $g > /dev/null 2> $O/report.err; }
log "U_$g start (carry $LR_/model_$K0; hybrid: planner $HPL ins $(basename $HI) $HA % | all-RL: ins $(basename $RI) $RA %; training $H h)"
python -u experiments/day_1208/train_grasp_upright_ml.py --task $TK --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_$RN \
  --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/smoke/smoke.log 2>&1 || { echo "중단: smoke test 실패 ($O/smoke/smoke.log)" > $O/status.txt; log "U_$g: smoke failed"; rep; exit 1; }
grep -q "inhand_angle_over" $O/smoke/smoke.log && grep -q "gear_knocked_over" $O/smoke/smoke.log || { echo "중단: 새 보상 항목이 smoke test에 없음" > $O/status.txt; log "U_$g: new reward terms missing"; rep; exit 1; }
log "U_$g train start (max $H h, until $(date -d "+$H hours" +%H:%M) or so)"
python -u experiments/day_1208/train_grasp_upright_ml.py --task $TK --num_envs 256 --seed 42 --headless --max_iterations 100000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.005 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/train/train_console.log 2>&1 &
TP=$!; END=$(( $(date +%s) + H * 3600 )); WHY="wall-clock limit"
while kill -0 $TP 2>/dev/null; do
  sleep 60
  if grep -a -E "Mean reward|Mean value_function loss" $O/train/train_console.log | tail -5 | grep -q -i "nan\|inf"; then WHY="NaN/inf in the training log"; break; fi
  [ $(date +%s) -ge $END ] && break
done
if kill -0 $TP 2>/dev/null; then log "U_$g: stopping training ($WHY)"; kill -TERM $TP; sleep 30; kill -0 $TP 2>/dev/null && kill -KILL $TP; fi
wait $TP 2>/dev/null; RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1)
log "U_$g train end ($WHY; $RUN, last model_$LAST, $(grep -a -o 'Learning iteration [0-9]*' $O/train/train_console.log | tail -1))"
[ "$WHY" != "wall-clock limit" ] && { echo "중단: $WHY" > $O/status.txt; rep; exit 1; }
CK=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && ($1 % 500 == 0 || $1 == last)' | sort -rn)
for k in $CK; do hpgC $g record 42 $HI $O/rec/c${k}_s42.pt $RUN/model_$k.pt "${HX[@]}"; done
C=$(python3 - <<PY
import glob, re, torch
r = {}
for f in glob.glob("$O/rec/c*_s42.pt"):
    k = int(re.search(r"c(\d+)_s42", f).group(1)); d = torch.load(f, weights_only=False); H = d["t_hand"] >= 0; ih = d["hand"][:, 3]
    r[k] = 100 * float((H & (ih < 60)).float().mean())
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:2]))
PY
)
log "U_$g hand-off top 2 (seed 42, % handed off with < 60 deg in hand): $C"; rep
for ch in hybrid rlonly; do
  if [ $ch = hybrid ]; then I=$HI; A0=$HA; P0=$HP; X=("${HX[@]}"); else I=$RI; A0=$RA; P0=$RP; X=(); fi
  for k in $C; do for s in 42 7 123; do hpgC $g $ch $s $I $O/e2e/${ch}_c${k}_s$s.pt $RUN/model_$k.pt "${X[@]}"; done
    [ -f $O/e2e/${ch}_c${k}_s123.pt ] && log "U_$g $ch model_$k e2e 42/7/123 $(seated $O/e2e/${ch}_c${k}_s{42,7,123}.pt) %"; done
  B=""; BM=-1
  for k in $C; do [ -f $O/e2e/${ch}_c${k}_s123.pt ] || continue; m=$(seated $O/e2e/${ch}_c${k}_s{42,7,123}.pt)
    python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)" && { B=$k; BM=$m; }; done
  [ -z "$B" ] && { echo "$ch: e2e failed (see $O/e2e)" >> $O/status.txt; continue; }
  for s in 1001 2002; do hpgC $g $ch $s $I $O/e2e/${ch}_c${B}_s$s.pt $RUN/model_$B.pt "${X[@]}"; done
  [ -f $O/e2e/${ch}_c${B}_s2002.pt ] || { echo "$ch: model_$B 1001/2002 failed" >> $O/status.txt; continue; }
  M5=$(mean5 $O/e2e/${ch}_c$B); echo "$ch $B" >> $O/best.txt
  python3 experiments/hybrid_gears/compare.py --title "$g $ch: upright carry model_$B vs model_$K0" --row "upright model_$B=$O/e2e/${ch}_c$B" --row "current (carry model_$K0)=$P0" \
    --json $O/compare_$ch.json > $O/compare_$ch.md 2> $O/compare_$ch.err
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
    if [ $ch = hybrid ]; then echo "$O/e2e/${ch}_c$B $HPL $HI $M5" > $Q7/adopted_$g.txt; else echo "$O/e2e/${ch}_c$B $RI $M5" > $Q7/adopted_allrl_$g.txt; fi
    echo "$RUN/model_$B.pt" > $Q7/carry_${g}_$ch.txt
    echo "$ch: adopted carry model_$B, 5 seeds $M5 % > $A0 %" >> $O/status.txt; log "U_$g ADOPTED ($ch) carry model_$B: 5 seeds $M5 % > $A0 %"
  else echo "$ch: not adopted (carry model_$B 5 seeds $M5 % <= $A0 %)" >> $O/status.txt; log "U_$g not adopted ($ch): model_$B $M5 % <= $A0 %"; fi
done
rep; log "STAGE U_$g DONE ($(tr '\n' ';' < $O/status.txt))"
