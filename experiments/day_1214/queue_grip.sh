#!/bin/bash
# 12-14 experiment 2 (after experiment 1): grip stiffness / friction, eval only, original hand-off rule (HOFF_K=1).
# Variants S3 (finger drive stiffness x3), F1 (friction 1.0 robot + gear), S3F1 (both) on medium + large hybrid, seeds 42/7/123;
# the best variant (mean over both gears) then on 1001/2002 (medium, large) and all 5 seeds of small.
source ~/shelf_retrieval/experiments/day_1214/lib14.sh; O=$Q14/grip; mkdir -p $O
while pgrep -f "queue_hoff[.]sh" > /dev/null; do sleep 60; done; while gpu_busy; do sleep 60; done
log "GRIP start"
declare -A V=([S3]="GRIP_STIFF=3" [F1]="GRIP_FRIC=1.0" [S3F1]="GRIP_STIFF=3 GRIP_FRIC=1.0")
for v in S3 F1 S3F1; do for g in medium large; do for s in 42 7 123; do
  hyb_eval $Q14/run_grip.py $g $s $O/${g}_${v}_s$s.pt HOFF_K=1 ${V[$v]} || { log "GRIP: $g $v s$s failed (see $O/${g}_${v}_s$s.out)"; grep -q GRIP $O/${g}_${v}_s$s.out || exit 1; }
  log "GRIP $v $g s$s seated $(seated $O/${g}_${v}_s$s.pt) | $(grep -m3 '^GRIP' $O/${g}_${v}_s$s.out | tr '\n' ' ' | cut -c1-200)"; done; done; done
B=$(python3 - <<'PY'
import torch, os
os.chdir(os.path.expanduser("~/shelf_retrieval")); O = "experiments/day_1214/grip"
sc = {v: sum(float(torch.load(f"{O}/{g}_{v}_s{s}.pt", weights_only=False)["seated"].float().mean()) for g in ("medium", "large") for s in (42, 7, 123))
      for v in ("S3", "F1", "S3F1") if all(os.path.exists(f"{O}/{g}_{v}_s{s}.pt") for g in ("medium", "large") for s in (42, 7, 123))}
print(max(sc, key=sc.get))
PY
); log "GRIP best on 42/7/123: $B"; echo $B > $O/best.txt
for g in medium large; do for s in 1001 2002; do hyb_eval $Q14/run_grip.py $g $s $O/${g}_${B}_s$s.pt HOFF_K=1 ${V[$B]}; log "GRIP $B $g s$s seated $(seated $O/${g}_${B}_s$s.pt)"; done; done
for s in 42 7 123 1001 2002; do hyb_eval $Q14/run_grip.py small $s $O/small_${B}_s$s.pt HOFF_K=1 ${V[$B]}; log "GRIP $B small s$s seated $(seated $O/small_${B}_s$s.pt)"; done
python $Q14/report_grip.py >> $NL 2>&1; log "GRIP DONE"
