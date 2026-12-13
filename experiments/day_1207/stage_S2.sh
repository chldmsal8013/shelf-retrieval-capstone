#!/bin/bash
# 12-07 S-grasp, finish without the 15:30 limit (user 12-07 11:00: "S-grasp 평가 시간 지나고 끝까지 해줘"). Runs after stage_S.sh (from
# finalize.sh): the hand-off evaluation of every checkpoint (every 500 iterations + last, start model_6500 excluded), top 2, e2e 42 / 7 / 123
# in both chains, best per chain -> 1001 / 2002, adoption per chain (5-seed mean higher). Finished runs are reused (same files as stage_S.sh);
# the adoption is decided again from scratch on the complete results.
source ~/shelf_retrieval/experiments/day_1207/lib9.sh
DL=$(date -d "2026-12-08 12:00" +%s)  # no GPU deadline for this stage (user)
O=$Q7/S_grasp; [ -s $O/run.txt ] || { log "S_grasp2: no training run, nothing to finish"; exit 0; }
RUN=$(cat $O/run.txt); read C0 HP HI HA RP RI RA < $O/start.txt; K0=6500; HPL=v2
grep -q "^중단\|^미실행: 14:00" $O/status.txt 2>/dev/null && { log "S_grasp2: stage stopped before the evaluation ($(head -c 80 $O/status.txt)), nothing to finish"; exit 0; }
log "S_grasp2 start (finish the evaluation without the 15:30 limit)"
# undo any adoption of stage_S.sh: decided again below on the complete results
echo "$HP $HPL $HI $HA" > $Q7/adopted_small.txt; grep -q S_grasp $Q7/adopted_allrl_small.txt 2>/dev/null && rm -f $Q7/adopted_allrl_small.txt; rm -f $Q7/carry_small_*.txt $O/best.txt
LAST=$(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | tail -1)
for k in $(ls $RUN | grep -o "model_[0-9]*" | sed 's/model_//' | sort -n | awk -v k0=$K0 -v last=$LAST '$1 != k0 && ($1 % 500 == 0 || $1 == last)' | sort -rn); do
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
log "S_grasp2 hand-off top 2 (all checkpoints, seed 42): $C"
: > $O/status.txt
for ch in hybrid rlonly; do
  if [ $ch = hybrid ]; then I=$HI; A0=$HA; P0=$HP; else I=$RI; A0=$RA; P0=$RP; fi
  for k in $C; do for s in 42 7 123; do hpgC small $ch $s $I $O/e2e/${ch}_c${k}_s$s.pt $RUN/model_$k.pt; done
    log "S_grasp2 $ch model_$k e2e 42/7/123 $(seated $O/e2e/${ch}_c${k}_s{42,7,123}.pt) %"; done
  B=""; BM=-1
  for k in $C; do [ -f $O/e2e/${ch}_c${k}_s123.pt ] || continue; m=$(seated $O/e2e/${ch}_c${k}_s{42,7,123}.pt)
    python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)" && { B=$k; BM=$m; }; done
  [ -z "$B" ] && { echo "$ch: e2e failed (see $O/e2e)" >> $O/status.txt; continue; }
  for s in 1001 2002; do hpgC small $ch $s $I $O/e2e/${ch}_c${B}_s$s.pt $RUN/model_$B.pt; done
  [ -f $O/e2e/${ch}_c${B}_s2002.pt ] || { echo "$ch: model_$B 1001/2002 failed" >> $O/status.txt; continue; }
  M5=$(mean5 $O/e2e/${ch}_c$B); echo "$ch $B" >> $O/best.txt
  python3 experiments/hybrid_gears/compare.py --title "small $ch: S-grasp carry model_$B vs model_$K0" --row "S-grasp model_$B=$O/e2e/${ch}_c$B" --row "current (carry model_$K0)=$P0" \
    --json $O/compare_$ch.json > $O/compare_$ch.md 2> $O/compare_$ch.err
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
    if [ $ch = hybrid ]; then echo "$O/e2e/${ch}_c$B $HPL $HI $M5" > $Q7/adopted_small.txt; else echo "$O/e2e/${ch}_c$B $RI $M5" > $Q7/adopted_allrl_small.txt; fi
    echo "$RUN/model_$B.pt" > $Q7/carry_small_$ch.txt
    echo "$ch: adopted carry model_$B, 5 seeds $M5 % > $A0 %" >> $O/status.txt; log "S_grasp2 ADOPTED ($ch) carry model_$B: 5 seeds $M5 % > $A0 %"
  else echo "$ch: not adopted (carry model_$B 5 seeds $M5 % <= $A0 %)" >> $O/status.txt; log "S_grasp2 not adopted ($ch): model_$B $M5 % <= $A0 %"; fi
done
echo "(평가는 사용자 요청으로 15:30 이후까지 끝까지 진행)" >> $O/status.txt
python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2> $O/final.err
python3 experiments/day_1207/report_S.py > /dev/null 2> $O/report.err; log "S_grasp2 DONE ($(tr '\n' ';' < $O/status.txt))"
