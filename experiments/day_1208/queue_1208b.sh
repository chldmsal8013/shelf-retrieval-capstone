#!/bin/bash
# 12-08 (user: 2nd priority): R_small (small Reorient fitted to the S-grasp carry). Stage end by exit code, heartbeat every hour.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1208/lib10.sh; HB=$Q7/heartbeat.log
( while true; do sleep 3600; echo "[$(date '+%m-%d %H:%M')] 살아 있음 | R_small | $(tail -c 300000 $Q7/R_small/train/train_console.log 2>/dev/null | grep -a -o 'Learning iteration [0-9]*' | tail -1) | 기록 $(ls $Q7/R_small/record/hrec_s*[0-9].pt 2>/dev/null | wc -l)/12 | e2e $(ls $Q7/R_small/e2e/*_s*.pt 2>/dev/null | grep -vc hyb) | GPU $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null)" >> $HB; done ) & HBP=$!
log "== Q8 R_small start"; bash experiments/day_1208/stage_R.sh > $Q7/stage_R.console 2>&1; rc=$?; log "== Q8 R_small end (exit $rc)"
kill $HBP 2>/dev/null; log "QUEUE-1208b DONE"
