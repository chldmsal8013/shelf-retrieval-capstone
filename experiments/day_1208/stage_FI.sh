#!/bin/bash
# 12-08 (user: run the next one after R_small): fit a small insertion policy to the S-grasp carry. usage: stage_FI.sh <rlonly|hybrid>
#   rlonly: states = Reorient hand-overs (RECORD_SWITCH, seeds 8001-8012) with the S-grasp carry and the Reorient chosen in R_small (R_small/best.txt);
#           start = adopted all-RL small insertion; env Place-InsertFromBridge-Small-V0; e2e = all-RL chain with that Reorient.
#   hybrid: states = v2 planner cuRobo end states (RECORD_BRIDGE, seeds 9001-9012) with the S-grasp carry; start = adopted hybrid small
#           insertion; env Place-InsertFromHybrid-Small-V0; e2e = hybrid chain.
# LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate -0.005, save every 50, 4 h, NaN stops it, no evaluation while training.
# Candidates every 500 iterations + last (start excluded): e2e seed 42 -> top 2 -> 7 / 123 -> best -> 1001 / 2002; adopted only if the 5-seed
# mean of the whole chain beats the current one (all-RL: adopted_allrl_small, hybrid: adopted_small). Report experiments/2026-12-08_FI_<mode>.md.
source ~/shelf_retrieval/experiments/day_1208/lib10.sh
M=$1; g=small; O=$Q7/FI_$M; D=$O/record; mkdir -p $O/train $O/e2e $O/smoke $D; rm -f $O/status.txt
CK=$(cat experiments/day_1207/carry_small_rlonly.txt); read T C <<< "$(carry_of small)"
if [ $M = rlonly ]; then
  RB=$(cat $Q7/R_small/best.txt 2>/dev/null); RO=$(cat $Q7/R_small/run.txt)/model_$RB.pt; [ -f "$RO" ] || RO=$(ro_of small)
  P0=$(cur_allrl small); INS0=$(cur_allrl_ins small); A0=$(mean5 $P0); TI=Isaac-ShelfRetrieval-Place-InsertFromBridge-Small-V0
  # the current chain (adopted carry + adopted Reorient [new one if R_small was adopted] + current insertion) is what we compare against
  [ -f $Q7/reorient_small.txt ] && RO=$(cat $Q7/reorient_small.txt)
else
  read P0 PL INS0 A0 < $Q7/adopted_small.txt; RO=-; TI=Isaac-ShelfRetrieval-Place-InsertFromHybrid-Small-V0; fi
LR_=$(basename $(dirname $INS0)); K0=$(basename $INS0 .pt | sed 's/model_//'); RN=insert_fi_${M}_small
echo "$M $CK $RO $INS0 $P0 $A0" > $O/start.txt
log "FI_$M start (carry $(basename $(dirname $CK))/$(basename $CK); Reorient $RO; insertion $LR_/model_$K0; current chain $A0 %)"
# e2e <seed> <insertion ckpt> <out.pt> [VAR=val ...]
e2e() { local s=$1 I=$2 OUT=$3; shift 3; [ -f $OUT ] && return 0
  if [ $M = rlonly ]; then local A="--after reorient_rl --reorient $RO $ROARGS"; else local A="--after bridge_rl --joint_steps 0"; fi
  env RAMP=25 RAMP_FROM=0.63 HYB_PLANNER=v2 HYB_GEAR=small HYB_MODE=$M HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep "$@" \
    timeout 1500 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline --seed $s --num_envs 256 --carry $CK --insert $I --headless $A --out $OUT > ${OUT%.pt}.out 2>&1; }
if [ $M = rlonly ]; then
  for s in $(seq 8001 8012); do [ -f $D/srec_s$s.pt ] && continue
    env RAMP=25 RAMP_FROM=0.63 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep RECORD_SWITCH=$D/srec_s$s.pt timeout 3000 python -u experiments/reorient/pipe_reorient.py \
      --fk_dir scripts/pipeline --seed $s --num_envs 256 --carry $CK --after reorient_rl --reorient $RO --insert $INS0 $ROARGS --out $D/srec_s$s.pipe.pt > $D/srec_s$s.pipe.out 2>&1; done
  python - > $O/merge.log 2>&1 <<PY
import torch, os
D = "$D"
def m(seeds, name):
    L = [torch.load(f"{D}/srec_s{s}.pt", weights_only=False) for s in seeds if os.path.exists(f"{D}/srec_s{s}.pt")]; L = [d for d in L if d]
    K = [k for k, v in L[0].items() if torch.is_tensor(v) and v.dim() >= 1 and k != "peg_xy"]
    o = {k: torch.cat([d[k] for d in L]) for k in K}; keep = o["held"].bool(); o = {k: v[keep] for k, v in o.items()}
    o["inhand_switch"] = o["inhand"].clone(); o["inhand"] = o["inhand_handoff"].clone(); o["joint_names"] = L[0]["joint_names"]
    torch.save(o, f"{D}/{name}.pt"); print(name, len(o["q"]), "held switch states")
m(range(8001, 8011), "train"); m(range(8011, 8013), "test")
PY
else
  for s in $(seq 9001 9012); do e2e $s $INS0 $D/pipe_s$s.pt RECORD_BRIDGE=$D/rec_s$s.pt; done
  python experiments/hybrid_gears/merge.py $D > $O/merge.log 2>&1
fi
[ -f $D/train.pt ] || { echo "중단: 상태 기록 실패 ($O/merge.log)" > $O/status.txt; log "FI_$M: recording failed"; exit 1; }
log "FI_$M states: $(tr '\n' ' ' < $O/merge.log | cut -c1-200)"
SHELF_BRIDGE_STATES=$(pwd)/$D/train.pt python -u scripts/rsl_rl/train.py --task $TI --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_$RN \
  --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/smoke/smoke.log 2>&1 || { echo "중단: smoke test 실패" > $O/status.txt; log "FI_$M: smoke failed"; exit 1; }
H=4; log "FI_$M train start (max $H h, until $(date -d "+$H hours" +%H:%M) or so)"
SHELF_BRIDGE_STATES=$(pwd)/$D/train.pt python -u scripts/rsl_rl/train.py --task $TI --num_envs 256 --seed 42 --headless --max_iterations 100000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $LR_ --checkpoint model_$K0.pt > $O/train/train_console.log 2>&1 &
TP=$!; END=$(( $(date +%s) + H * 3600 )); WHY="wall-clock limit"
while kill -0 $TP 2>/dev/null; do sleep 60
  if grep -a -E "Mean reward|Mean value_function loss" $O/train/train_console.log | tail -5 | grep -q -i "nan\|inf"; then WHY="NaN/inf in the training log"; break; fi
  [ $(date +%s) -ge $END ] && break; done
if kill -0 $TP 2>/dev/null; then log "FI_$M: stopping training ($WHY)"; kill -TERM $TP; sleep 30; kill -0 $TP 2>/dev/null && kill -KILL $TP; fi
wait $TP 2>/dev/null; RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1); log "FI_$M train end ($WHY; $RUN, last model_$LAST)"
[ "$WHY" != "wall-clock limit" ] && { echo "중단: $WHY" > $O/status.txt; exit 1; }
CKS=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && ($1 % 500 == 0 || $1 == last)' | sort -rn)
for k in $CKS; do e2e 42 $RUN/model_$k.pt $O/e2e/i${k}_s42.pt; done
C=$(for k in $CKS; do [ -f $O/e2e/i${k}_s42.pt ] && echo "$(seated $O/e2e/i${k}_s42.pt) $k"; done | sort -rn | head -2 | cut -d' ' -f2 | tr '\n' ' ')
log "FI_$M seed 42 top 2: $C ($(for k in $CKS; do [ -f $O/e2e/i${k}_s42.pt ] && echo -n "$k:$(seated $O/e2e/i${k}_s42.pt) "; done))"
B=""; BM=-1
for k in $C; do for s in 7 123; do e2e $s $RUN/model_$k.pt $O/e2e/i${k}_s$s.pt; done; m=$(seated $O/e2e/i${k}_s{42,7,123}.pt)
  log "FI_$M model_$k 42/7/123 $m %"; python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)" && { B=$k; BM=$m; }; done
for s in 1001 2002; do e2e $s $RUN/model_$B.pt $O/e2e/i${B}_s$s.pt; done
M5=$(mean5 $O/e2e/i$B); echo "$B" > $O/best.txt
python3 experiments/hybrid_gears/compare.py --title "small $M: insertion model_$B fitted to the S-grasp carry vs model_$K0" --row "insertion model_$B=$O/e2e/i$B" \
  --row "current chain=$P0" --json $O/compare.json > $O/compare.md 2> $O/compare.err
CF="확인용 1001/2002 $(seated $O/e2e/i${B}_s{1001,2002}.pt) % vs $(seated ${P0}_s{1001,2002}.pt) %"
if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
  if [ $M = rlonly ]; then echo "$O/e2e/i$B $RUN/model_$B.pt $M5" > $Q7/adopted_allrl_small.txt; echo "$RO" > $Q7/reorient_small.txt
  else echo "$O/e2e/i$B v2 $RUN/model_$B.pt $M5" > $Q7/adopted_small.txt; fi
  echo "adopted: insertion model_$B, 5 seeds $M5 % > $A0 % ($CF)" > $O/status.txt
else echo "not adopted: insertion model_$B 5 seeds $M5 % <= $A0 % ($CF)" > $O/status.txt; fi
{ echo "# FI_$M: small insertion fitted to the S-grasp carry (2026-12-08)"; echo; echo "**Status:** $(cat $O/status.txt)"; echo
  echo "Carry \`$CK\`; Reorient \`$RO\`; start insertion \`$INS0\`; states $D ($(tr '\n' ' ' < $O/merge.log | cut -c1-120)); run \`$RUN\`, LR 2e-5, 4 h."; echo
  echo "Seed 42 per checkpoint: $(for k in $CKS; do [ -f $O/e2e/i${k}_s42.pt ] && echo -n "model_$k $(seated $O/e2e/i${k}_s42.pt) % · "; done)"; echo; cat $O/compare.md; } > experiments/2026-12-08_FI_$M.md
log "STAGE FI_$M DONE ($(cat $O/status.txt))"
