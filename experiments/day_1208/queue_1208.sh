#!/bin/bash
# 12-07 evening (user: 1st priority): upright grasp medium -> large, one sim at a time, stage end by exit code, heartbeat every hour.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1208/lib10.sh
HB=$Q7/heartbeat.log; log "QUEUE-1208 start: U_medium -> U_large"
for g in medium large; do
  ( while true; do sleep 3600; echo "[$(date '+%m-%d %H:%M')] 살아 있음 | U_$g | $(tail -c 300000 $Q7/U_$g/train/train_console.log 2>/dev/null | grep -a -o 'Learning iteration [0-9]*' | tail -1) | 최근 $(ls -t $Q7/U_$g/rec $Q7/U_$g/e2e 2>/dev/null | grep '\.pt$' | head -1) | GPU $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null)" >> $HB; done ) & HBP=$!
  log "== Q8 U_$g start"; bash experiments/day_1208/stage_U.sh $g > $Q7/stage_U_$g.console 2>&1; rc=$?; log "== Q8 U_$g end (exit $rc)"
  kill $HBP 2>/dev/null
done
log "QUEUE-1208 DONE"
