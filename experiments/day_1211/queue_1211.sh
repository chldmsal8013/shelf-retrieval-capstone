#!/bin/bash
# 12-11 queue (user "ok"): S2 (small upright grasp round 2, 5 h) -> if a carry passes the hand-off gate: R2 (all-RL Reorient refit, 4 h)
# -> FI2 hybrid (hybrid insertion refit, 4 h). One sim at a time; waits for a free GPU first. Heartbeat every hour in heartbeat.log.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1211/lib11.sh
gpu_busy() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -e gnome-remote-desktop -e rustdesk | grep -q .; }
( while true; do sleep 3600; echo "[$(date '+%m-%d %H:%M')] alive | $(tail -1 $NL | cut -c1-120) | $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)" >> experiments/day_1211/heartbeat.log; done ) &
HB=$!; trap "kill $HB 2>/dev/null" EXIT
log "QUEUE-1211: waiting for a free GPU"; while gpu_busy; do sleep 120; done
log "QUEUE-1211: start S2"; bash experiments/day_1211/stage_S2.sh > experiments/day_1211/stage_S2.out 2>&1; log "QUEUE-1211: S2 exit $?"
if [ -f experiments/day_1211/carry_new_small.txt ]; then
  bash experiments/day_1211/stage_R2.sh > experiments/day_1211/stage_R2.out 2>&1; log "QUEUE-1211: R2 exit $?"
  bash experiments/day_1211/stage_FI2.sh hybrid > experiments/day_1211/stage_FI2.out 2>&1; log "QUEUE-1211: FI2 hybrid exit $?"
else log "QUEUE-1211: no carry passed the S2 gate -> R2 / FI2 not run"; fi
log "QUEUE-1211 DONE"
