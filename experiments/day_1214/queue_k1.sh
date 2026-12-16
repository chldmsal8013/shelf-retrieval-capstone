#!/bin/bash
# 12-14: same-code baseline (HOFF_K=1 = original rule, original grip) for every gear and seed, because a rerun of the adopted chain
# differs from the stored file by ~1 %p (medium s42: 61.33 vs 60.16). Runs after experiments 1 and 2; both reports then compare to it.
source ~/shelf_retrieval/experiments/day_1214/lib14.sh; O=$Q14/hoff
while pgrep -f "queue_(hoff|grip)[.]sh" > /dev/null; do sleep 60; done; while gpu_busy; do sleep 60; done
log "K1 baseline start"
for g in medium large small; do for s in 42 7 123 1001 2002; do hyb_eval $Q14/run_hoff.py $g $s $O/${g}_k1_s$s.pt HOFF_K=1; log "K1 $g s$s seated $(seated $O/${g}_k1_s$s.pt)"; done; done
python $Q14/report_hoff.py >> $NL 2>&1; python $Q14/report_grip.py >> $NL 2>&1; log "K1 DONE (reports rewritten against the K=1 baseline)"
