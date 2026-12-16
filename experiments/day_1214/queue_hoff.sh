#!/bin/bash
# 12-14 experiment 1: hybrid hand-off streak fix, eval only. Check (K=1 must reproduce the adopted seed-42 result), then K=10 x 3 gears x 5 seeds.
source ~/shelf_retrieval/experiments/day_1214/lib14.sh; O=$Q14/hoff; mkdir -p $O
while gpu_busy; do sleep 60; done
log "HOFF start"
hyb_eval $Q14/run_hoff.py medium 42 $O/medium_k1_s42.pt HOFF_K=1 || { log "HOFF: K=1 check run failed (see $O/medium_k1_s42.out)"; exit 1; }
log "HOFF check K=1 medium s42: $(seated $O/medium_k1_s42.pt) (adopted file: $(seated $(cut -d' ' -f1 experiments/day_1211/adopted_medium.txt)_s42.pt))"
for g in medium large small; do for s in 42 7 123 1001 2002; do
  hyb_eval $Q14/run_hoff.py $g $s $O/${g}_k10_s$s.pt HOFF_K=10 || log "HOFF: $g s$s failed"
  log "HOFF $g s$s K=10 seated $(seated $O/${g}_k10_s$s.pt)"; done; done
python $Q14/report_hoff.py >> $NL 2>&1; log "HOFF DONE"
