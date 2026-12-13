#!/bin/bash
# 12-07 S-grasp (user request 12-07 night): fine-tune the small carry (grasp) policy to hold the gear straight.
# Env Place-CarryFix-Small-Upright-V0 (config/ur5/grasp_upright_env_cfg.py), from CarryFix-Small model_6500, LR 2e-5 fixed, entropy 0.005,
# 256 envs, action_rate -0.005, save every 50, training until 14:00 (killed by PID; NaN stops it). Not started ("미실행") if < 1 h fits.
# Candidates (start checkpoint model_6500 excluded): every 500 iterations + the last, hand-off only (HYB_MODE=record, seed 42), score =
# % of envs handed off with the gear < 60 deg in hand; top 2 -> e2e 42 / 7 / 123 in BOTH chains (all-RL: Reorient + adopted all-RL
# insertion; hybrid: v2 planner + adopted hybrid insertion) -> per chain the best -> 1001 / 2002; per chain adopted only if its 5-seed mean
# beats the chain's current one. All GPU work by 15:30. Report experiments/2026-12-07_S_grasp.md.
source ~/shelf_retrieval/experiments/day_1207/lib9.sh
O=$Q7/S_grasp; mkdir -p $O/train $O/rec $O/e2e $O/smoke; rm -f $O/status.txt
TK=Isaac-ShelfRetrieval-Place-CarryFix-Small-Upright-V0; LR_=2026-11-27_10-26-51_carryfix_small; K0=6500; C0=$LOGS/$LR_/model_$K0.pt; RN=carry_upright_small
read HP HPL HI HA < $Q7/adopted_small.txt; RP=$(cur_allrl small); RI=$(cur_allrl_ins small); RA=$(mean5 $RP)
echo "$C0 $HP $HI $HA $RP $RI $RA" > $O/start.txt
rep() { python3 experiments/day_1207/report_S.py > /dev/null 2> $O/report.err; }
H=$(python3 -c "print(round(max(0, min(($TL - $(date +%s)) / 3600, ($(left_min) - 90) / 60)), 2))")
log "S_grasp start (carry $LR_/model_$K0; hybrid: ins $(basename $HI) $HA % | all-RL: ins $(basename $RI) $RA %; training $H h)"
if ! python3 -c "import sys; sys.exit(0 if $H >= 1.0 else 1)"; then echo "미실행: 14:00 전에 1시간 이상 학습할 수 없음 ($H h)" > $O/status.txt; log "S_grasp: DEADLINE, not started (미실행)"; rep; exit 0; fi
python -u experiments/day_1207/train_grasp_upright.py --task $TK --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_carry_upright \
  --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/smoke/smoke.log 2>&1 || { echo "중단: smoke test 실패 ($O/smoke/smoke.log)" > $O/status.txt; log "S_grasp: smoke failed"; rep; exit 1; }
grep -q "inhand_angle_over" $O/smoke/smoke.log && grep -q "gear_knocked_over" $O/smoke/smoke.log || { echo "중단: 새 보상 항목이 smoke test에 없음" > $O/status.txt; log "S_grasp: new reward terms missing"; rep; exit 1; }
H=$(python3 -c "print(round(max(0, min(($TL - $(date +%s)) / 3600, ($(left_min) - 90) / 60)), 2))")
log "S_grasp train start (max $H h, until $(date -d "@$(( $(date +%s) + ${H%.*} * 3600 ))" +%H:%M) or so)"
python -u experiments/day_1207/train_grasp_upright.py --task $TK --num_envs 256 --seed 42 --headless --max_iterations 100000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.005 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/train/train_console.log 2>&1 &
TP=$!; END=$(python3 -c "print(int($(date +%s) + $H * 3600))"); WHY="wall-clock limit"
while kill -0 $TP 2>/dev/null; do
  sleep 60
  if grep -a -E "Mean reward|Mean value_function loss" $O/train/train_console.log | tail -5 | grep -q -i "nan\|inf"; then WHY="NaN/inf in the training log"; break; fi
  [ $(date +%s) -ge $END ] && break
done
if kill -0 $TP 2>/dev/null; then log "S_grasp: stopping training ($WHY)"; kill -TERM $TP; sleep 30; kill -0 $TP 2>/dev/null && kill -KILL $TP; fi
wait $TP 2>/dev/null; RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1)
log "S_grasp train end ($WHY; $RUN, last model_$LAST, $(grep -a -o 'Learning iteration [0-9]*' $O/train/train_console.log | tail -1))"
[ "$WHY" != "wall-clock limit" ] && { echo "중단: $WHY" > $O/status.txt; rep; exit 1; }
# hand-off only evaluation of the checkpoints (start checkpoint excluded), newest first so the latest ones are surely in
CK=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && ($1 % 500 == 0 || $1 == last)' | sort -rn)
for k in $CK; do [ "$(left_min)" -gt 70 ] || { log "S_grasp: hand-off evals stopped at model_$k (time)"; break; }
  hpgC small record 42 $HI $O/rec/c${k}_s42.pt $RUN/model_$k.pt; done
C=$(python3 - <<PY
import glob, re, torch
r = {}
for f in glob.glob("$O/rec/c*_s42.pt"):
    k = int(re.search(r"c(\d+)_s42", f).group(1)); d = torch.load(f, weights_only=False); H = d["t_hand"] >= 0; ih = d["hand"][:, 3]
    r[k] = 100 * float((H & (ih < 60)).float().mean())
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:2]))
PY
)
log "S_grasp hand-off top 2 (seed 42, % handed off with < 60 deg in hand): $C"
for ch in hybrid rlonly; do
  if [ $ch = hybrid ]; then I=$HI; else I=$RI; fi
  for k in $C; do for s in 42 7 123; do hpgC small $ch $s $I $O/e2e/${ch}_c${k}_s$s.pt $RUN/model_$k.pt; done
    [ -f $O/e2e/${ch}_c${k}_s123.pt ] && log "S_grasp $ch model_$k e2e 42/7/123 $(seated $O/e2e/${ch}_c${k}_s{42,7,123}.pt) %"; done
done
for ch in hybrid rlonly; do
  if [ $ch = hybrid ]; then I=$HI; A0=$HA; P0=$HP; else I=$RI; A0=$RA; P0=$RP; fi
  B=""; BM=-1
  for k in $C; do [ -f $O/e2e/${ch}_c${k}_s123.pt ] || continue; m=$(seated $O/e2e/${ch}_c${k}_s{42,7,123}.pt)
    python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)" && { B=$k; BM=$m; }; done
  [ -z "$B" ] && { echo "$ch: 미실행 (e2e 42/7/123 not finished)" >> $O/status.txt; continue; }
  for s in 1001 2002; do hpgC small $ch $s $I $O/e2e/${ch}_c${B}_s$s.pt $RUN/model_$B.pt; done
  [ -f $O/e2e/${ch}_c${B}_s2002.pt ] || { echo "$ch: 미실행 (model_$B 1001/2002 not finished before 15:30)" >> $O/status.txt; continue; }
  M5=$(mean5 $O/e2e/${ch}_c$B); echo "$ch $B" >> $O/best.txt
  python3 experiments/hybrid_gears/compare.py --title "small $ch: S-grasp carry model_$B vs model_$K0" --row "S-grasp model_$B=$O/e2e/${ch}_c$B" --row "current (carry model_$K0)=$P0" \
    --json $O/compare_$ch.json > $O/compare_$ch.md 2> $O/compare_$ch.err
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
    if [ $ch = hybrid ]; then echo "$O/e2e/${ch}_c$B $HPL $HI $M5" > $Q7/adopted_small.txt; else echo "$O/e2e/${ch}_c$B $RI $M5" > $Q7/adopted_allrl_small.txt; fi
    echo "$RUN/model_$B.pt" > $Q7/carry_small_$ch.txt
    echo "$ch: adopted carry model_$B, 5 seeds $M5 % > $A0 %" >> $O/status.txt; log "S_grasp ADOPTED ($ch) carry model_$B: 5 seeds $M5 % > $A0 %"
  else echo "$ch: not adopted (carry model_$B 5 seeds $M5 % <= $A0 %)" >> $O/status.txt; log "S_grasp not adopted ($ch): model_$B $M5 % <= $A0 %"; fi
done
python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2> $O/final.err
rep; log "STAGE S_grasp DONE ($(tr '\n' ';' < $O/status.txt))"
