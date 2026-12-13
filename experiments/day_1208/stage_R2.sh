#!/bin/bash
# R2 (12-08, used only if R_small fails without a better Reorient hand-over rate): same as stage_R.sh with LR 2e-4 (the original Reorient LR) and the R_small hand-off states.
# 12-08 (user: 2nd priority): fit the small Reorient (all-RL chain) to the S-grasp carry (model_9000, adopted 12-07 for both chains).
# 1. hand-off states of the new carry: pipe_reorient RECORD_HANDOFF, seeds 7001-7012 one at a time (train 7001-7010, test 7011-7012),
#    same command as the 12-02 recording (night_1201/lib.sh pipe / record_handoff) with --carry = S-grasp model_9000.
# 2. fine-tune Reorient-FromHandoff-Small-V3 from the current small Reorient (model_14500) on those states: LR 5e-5 fixed, entropy 0.001,
#    256 envs, action_rate -0.005, save every 50, 4 h, NaN stops it. No evaluation while training (one sim at a time).
# 3. candidates every 500 iterations + last (start checkpoint excluded): all-RL e2e seed 42 with the S-grasp carry and the adopted all-RL
#    small insertion -> top 2 -> 7 / 123 -> best -> 1001 / 2002; adopted only if the 5-seed mean beats the current chain (33.3 %).
# Report experiments/2026-12-08_R2_small.md.
source ~/shelf_retrieval/experiments/day_1208/lib10.sh
g=small; O=$Q7/R2_small; D=$Q7/R_small/record; mkdir -p $O/train $O/e2e $O/smoke $D; rm -f $O/status.txt
CK=$(cat experiments/day_1207/carry_small_rlonly.txt); RO0=$(ro_of small); RP=$(cur_allrl small); RI=$(cur_allrl_ins small); RA=$(mean5 $RP)
RRUN0=$(basename $(dirname $RO0)); K0=$(basename $RO0 .pt | sed 's/model_//'); TR=Isaac-ShelfRetrieval-Reorient-FromHandoff-Small-V3; RN=reorient_small_sg2
echo "$CK $RO0 $RP $RI $RA" > $O/start.txt
log "R2_small start (carry $CK; Reorient $RRUN0/model_$K0; all-RL ins $(basename $RI), current $RA %)"
read T C <<< "$(carry_of small)"
for s in $(seq 7001 7012); do [ -f $D/hrec_s$s.pt ] && continue
  env RAMP=25 RAMP_FROM=0.63 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep RECORD_HANDOFF=$D/hrec_s$s.pt timeout 3000 python -u experiments/reorient/pipe_reorient.py \
    --fk_dir scripts/pipeline --seed $s --num_envs 256 --carry $CK --after reorient_rl --reorient $RO0 --insert $RI --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 \
    --score_scales 10 20 4 0.5 --out $D/hrec_s$s.pipe.pt > $D/hrec_s$s.pipe.out 2>&1; done
python experiments/insert_handoff/merge.py $D/handoff_train.pt $(for s in $(seq 7001 7010); do echo $D/hrec_s$s.pt; done) >> $O/merge.log 2>&1
python experiments/insert_handoff/merge.py $D/handoff_test.pt $D/hrec_s7011.pt $D/hrec_s7012.pt >> $O/merge.log 2>&1
[ -f $D/handoff_train.pt ] || { echo "중단: hand-off 기록 실패 ($O/merge.log)" > $O/status.txt; log "R2_small: recording failed"; exit 1; }
log "R2_small hand-off states: $(python3 -c "import torch;print(len(torch.load('$D/handoff_train.pt',weights_only=False)['q']), 'train /', len(torch.load('$D/handoff_test.pt',weights_only=False)['q']), 'test')")"
SHELF_HANDOFF_STATES=$(pwd)/$D/handoff_train.pt python -u scripts/rsl_rl/train.py --task $TR --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_$RN \
  --resume --load_run $RRUN0 --checkpoint model_$K0.pt > $O/smoke/smoke.log 2>&1 || { echo "중단: smoke test 실패" > $O/status.txt; log "R2_small: smoke failed"; exit 1; }
H=4; log "R2_small train start (max $H h, until $(date -d "+$H hours" +%H:%M) or so)"
SHELF_HANDOFF_STATES=$(pwd)/$D/handoff_train.pt python -u scripts/rsl_rl/train.py --task $TR --num_envs 256 --seed 42 --headless --max_iterations 100000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0002 \
  --resume --load_run $RRUN0 --checkpoint model_$K0.pt > $O/train/train_console.log 2>&1 &
TP=$!; END=$(( $(date +%s) + H * 3600 )); WHY="wall-clock limit"
while kill -0 $TP 2>/dev/null; do sleep 60
  if grep -a -E "Mean reward|Mean value_function loss" $O/train/train_console.log | tail -5 | grep -q -i "nan\|inf"; then WHY="NaN/inf in the training log"; break; fi
  [ $(date +%s) -ge $END ] && break; done
if kill -0 $TP 2>/dev/null; then log "R2_small: stopping training ($WHY)"; kill -TERM $TP; sleep 30; kill -0 $TP 2>/dev/null && kill -KILL $TP; fi
wait $TP 2>/dev/null; RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1)
log "R2_small train end ($WHY; $RUN, last model_$LAST)"
[ "$WHY" != "wall-clock limit" ] && { echo "중단: $WHY" > $O/status.txt; exit 1; }
# hpgR <seed> <reorient ckpt> <out.pt>: all-RL e2e with the S-grasp carry and the given Reorient (same command as hpgC rlonly)
hpgR() { [ -f $3 ] && return 0; env RAMP=25 RAMP_FROM=0.63 HYB_PLANNER=v2 HYB_GEAR=small HYB_MODE=rlonly HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep \
  timeout 1500 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline --seed $1 --num_envs 256 --carry $CK --insert $RI --headless \
  --after reorient_rl --reorient $2 $ROARGS --out $3 > ${3%.pt}.out 2>&1; }
CKS=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && ($1 % 500 == 0 || $1 == last)' | sort -rn)
for k in $CKS; do hpgR 42 $RUN/model_$k.pt $O/e2e/r${k}_s42.pt; done
C=$(for k in $CKS; do [ -f $O/e2e/r${k}_s42.pt ] && echo "$(seated $O/e2e/r${k}_s42.pt) $k"; done | sort -rn | head -2 | cut -d' ' -f2 | tr '\n' ' ')
log "R2_small seed 42 top 2: $C ($(for k in $CKS; do [ -f $O/e2e/r${k}_s42.pt ] && echo -n "$k:$(seated $O/e2e/r${k}_s42.pt) "; done))"
B=""; BM=-1
for k in $C; do for s in 7 123; do hpgR $s $RUN/model_$k.pt $O/e2e/r${k}_s$s.pt; done; m=$(seated $O/e2e/r${k}_s{42,7,123}.pt)
  log "R2_small model_$k 42/7/123 $m %"; python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)" && { B=$k; BM=$m; }; done
for s in 1001 2002; do hpgR $s $RUN/model_$B.pt $O/e2e/r${B}_s$s.pt; done
M5=$(mean5 $O/e2e/r$B); echo "$B" > $O/best.txt
python3 experiments/hybrid_gears/compare.py --title "small all-RL: Reorient model_$B (fit to the S-grasp carry) vs model_$K0" --row "Reorient model_$B=$O/e2e/r$B" \
  --row "current (Reorient model_$K0)=$RP" --json $O/compare.json > $O/compare.md 2> $O/compare.err
if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$RA') else 1)"; then
  echo "$O/e2e/r$B $RI $M5" > $Q7/adopted_allrl_small.txt; echo "$RUN/model_$B.pt" > $Q7/reorient_small.txt
  echo "adopted: Reorient model_$B, 5 seeds $M5 % > $RA % (확인용 1001/2002 $(seated $O/e2e/r${B}_s{1001,2002}.pt) % vs $(seated ${RP}_s{1001,2002}.pt) %)" > $O/status.txt
else echo "not adopted: Reorient model_$B 5 seeds $M5 % <= $RA % (확인용 1001/2002 $(seated $O/e2e/r${B}_s{1001,2002}.pt) % vs $(seated ${RP}_s{1001,2002}.pt) %)" > $O/status.txt; fi
{ echo "# R2_small: small Reorient retry (LR 2e-4) on the S-grasp carry (2026-12-08)"; echo; echo "**Status:** $(cat $O/status.txt)"; echo
  echo "Carry \`$CK\`; start Reorient \`$RO0\`; all-RL insertion \`$RI\`. Hand-off states: $D (seeds 7001-7010 train, 7011-7012 test). Training run \`$RUN\`, LR 2e-4, 4 h."; echo
  echo "Seed 42 per checkpoint: $(for k in $CKS; do [ -f $O/e2e/r${k}_s42.pt ] && echo -n "model_$k $(seated $O/e2e/r${k}_s42.pt) % · "; done)"; echo; cat $O/compare.md; } > experiments/2026-12-08_R2_small.md
log "STAGE R2_small DONE ($(cat $O/status.txt))"
