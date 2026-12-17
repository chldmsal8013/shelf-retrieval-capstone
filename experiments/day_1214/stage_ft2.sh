#!/bin/bash
# 12-14 (user: "1,2,3번 다 해줘"), one fine-tune + selection, eval with the chain it belongs to. usage: stage_ft.sh RM|GF
#   RM: all-RL medium Reorient with stronger drop / slip penalties (ro_drop, ro_slip -60 -> -150), from model_14100 on the medium carry
#       hand-off states (experiments/gear_medium/record, same carry model_4600). Eval: all-RL chain (carry 4600, new Reorient, adopted all-RL
#       insertion model_12500). Current: 44.61 %.
#   GF: hybrid medium insertion trained with robot + gear friction 1.0 (train_fric.py around train_tiltcomp_hybrid2.py, env
#       Place-InsertTiltComp-HybridMedium-V0 as J-medium), from model_16500 on the cuRobo end states (experiments/hybrid_medium/record).
#       Eval: hybrid chain with friction 1.0 and the 12-14 hand-off rule (run_grip.py GRIP_FRIC=1.0 HOFF_K=10). Current: 64.84 % (friction 0.5).
# LR 5e-5 (RM) / 2e-5 (GF) fixed, entropy 0.001, 256 envs, action_rate -0.005, save every 50, 4 h, NaN stops it. Candidates every 500 + last
# (start checkpoint excluded): seed 42 -> top 2 -> 7 / 123 -> best -> 1001 / 2002. 5-seed mean vs current, confirmation seeds reported.
source ~/shelf_retrieval/experiments/day_1214/lib14.sh
X=$1; O=$Q14/$X; mkdir -p $O/train $O/e2e $O/smoke; rm -f $O/status.txt; read T C <<< "$(carry_of medium)"
if [ $X = RM ]; then
  S0=$MED_RO; TASK=Isaac-ShelfRetrieval-Reorient-FromHandoff-Medium-V3; ST="SHELF_HANDOFF_STATES=$(pwd)/experiments/gear_medium/record/handoff_train.pt"
  PY=scripts/rsl_rl/train.py; LR=0.00005; OV="env.rewards.ro_drop.weight=-150.0 env.rewards.ro_slip.weight=-150.0"; RN=reorient_medium_drop
  read CP CI CA < experiments/day_1214/adopted_allrl_medium.txt; CUR=$CP; CURM=$CA
  ev() { [ -f $3 ] && return 0; env HYB_PLANNER=v2 HYB_GEAR=medium HYB_MODE=rlonly HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=medium TASK=$T GEAR=keep \
    timeout 1500 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline --seed $1 --num_envs 256 --carry $C --insert $CI --headless \
    --after reorient_rl --reorient $2 $ROARGS --out $3 > ${3%.pt}.out 2>&1; [ -f $3 ]; }
  cur5() { echo $(seated ${CUR}_s{42,7,123,1001,2002}.pt); }
else
  read AP APL S0 AM _ < experiments/day_1214/adopted_medium.txt; TASK=Isaac-ShelfRetrieval-Place-InsertTiltComp-HybridMedium-V0
  ST="SHELF_BRIDGE_STATES=$(pwd)/experiments/hybrid_medium/record/train.pt GRIP_FRIC=1.0 TRAIN_PY=$(pwd)/experiments/day_1207/train_tiltcomp_hybrid2.py"
  PY=experiments/day_1214/train_fric.py; LR=0.00002; OV=""; RN=insert_medium_fric1; CUR=$AP; CURM=$AM
  ev() { HYB_INS=$2 hyb_eval $Q14/run_grip.py medium $1 $3 HOFF_K=10 GRIP_FRIC=1.0; }
  cur5() { echo $AM; }
fi
R0=$(basename $(dirname $S0)); K0=$(basename $S0 .pt | sed 's/model_//')
log "$X start (from $R0/model_$K0, current $CURM %)"
env $ST python -u $PY --task $TASK --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_$RN --resume --load_run $R0 --checkpoint model_$K0.pt $OV \
  > $O/smoke/smoke.log 2>&1 || { echo "중단: smoke test 실패 ($O/smoke/smoke.log)" > $O/status.txt; log "$X: smoke failed"; exit 1; }
[ $X = GF ] && { grep -q "GRIP_FRIC object" $O/smoke/smoke.log || { echo "중단: 마찰 설정이 적용되지 않음" > $O/status.txt; log "$X: friction not applied"; exit 1; }; }
log "$X smoke ok $(grep -m2 'GRIP_FRIC' $O/smoke/smoke.log | tr '\n' ' ')"
H=4; log "$X train start (max $H h)"
env $ST python -u $PY --task $TASK --num_envs 256 --seed 42 --headless --max_iterations 100000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=$LR $OV \
  --resume --load_run $R0 --checkpoint model_$K0.pt > $O/train/train_console.log 2>&1 &
TP=$!; END=$(( $(date +%s) + H * 3600 )); WHY="wall-clock limit"; NH=$(( $(date +%s) + 3600 ))
while kill -0 $TP 2>/dev/null; do sleep 60
  if grep -a -E "Mean reward|Mean value_function loss" $O/train/train_console.log | tail -5 | grep -q -i "nan\|inf"; then WHY="NaN/inf in the training log"; break; fi
  [ $(date +%s) -ge $NH ] && { echo "[$(date '+%m-%d %H:%M')] $X training, $(grep -a 'Learning iteration' $O/train/train_console.log | tail -1 | xargs)" >> $Q14/heartbeat.log; NH=$(( NH + 3600 )); }
  [ $(date +%s) -ge $END ] && break; done
if kill -0 $TP 2>/dev/null; then log "$X: stopping training ($WHY)"; kill -TERM $TP; sleep 30; kill -0 $TP 2>/dev/null && kill -KILL $TP; fi
wait $TP 2>/dev/null; RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1); log "$X train end ($WHY; $RUN, last model_$LAST)"
[ "$WHY" != "wall-clock limit" ] && { echo "중단: $WHY" > $O/status.txt; exit 1; }
CKS=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && $1 > k0 + 50 && ($1 % 500 == 0 || $1 == last)' | sort -rn)
for k in $CKS; do ev 42 $RUN/model_$k.pt $O/e2e/c${k}_s42.pt; done
TOP=$(for k in $CKS; do [ -f $O/e2e/c${k}_s42.pt ] && echo "$(seated $O/e2e/c${k}_s42.pt) $k"; done | sort -rn | head -2 | cut -d' ' -f2 | tr '\n' ' ')
log "$X seed 42 top 2: $TOP ($(for k in $CKS; do [ -f $O/e2e/c${k}_s42.pt ] && echo -n "$k:$(seated $O/e2e/c${k}_s42.pt) "; done))"
B=""; BM=-1
for k in $TOP; do for s in 7 123; do ev $s $RUN/model_$k.pt $O/e2e/c${k}_s$s.pt; done; m=$(seated $O/e2e/c${k}_s{42,7,123}.pt)
  log "$X model_$k 42/7/123 $m %"; python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)" && { B=$k; BM=$m; }; done
for s in 1001 2002; do ev $s $RUN/model_$B.pt $O/e2e/c${B}_s$s.pt; done
M5=$(seated $O/e2e/c${B}_s{42,7,123,1001,2002}.pt); MC=$(seated $O/e2e/c${B}_s{1001,2002}.pt); echo "$RUN/model_$B.pt $M5 $MC" > $O/best.txt
if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$CURM') else 1)"; then V="higher"; else V="not higher"; fi
echo "model_$B: 5 seeds $M5 % vs current $CURM % ($V); 확인용 1001/2002 $MC %" > $O/status.txt
if [ $X = RM ] && [ $V = higher ]; then echo "$O/e2e/c$B $CI $M5" > $Q14/adopted_allrl_medium.txt; echo "$RUN/model_$B.pt" > $Q14/reorient_medium.txt; echo "adopted ($(cat $O/status.txt))" > $O/status.txt; fi
python3 $Q14/report_ft.py $X >> $NL 2>&1; log "STAGE $X DONE ($(cat $O/status.txt))"
