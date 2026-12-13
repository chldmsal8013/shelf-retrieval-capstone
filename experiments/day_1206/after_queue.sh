#!/bin/bash
# 12-03 user items ① / ②: waits for the 12-06 queue (queue.sh, pid given) to end, then stage G (auto-release sweep, eval only) and
# stage H (TiltComp fine-tune). queue.sh and its stages are not modified. A STOP file in experiments/day_1206 stops this too.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
QP=$1; while kill -0 $QP 2>/dev/null; do sleep 60; done
[ -f $Q6/STOP ] && { log "STOP file, G / H not started"; exit 0; }
log "AFTER-QUEUE start (G release sweep, then H TiltComp)"
for k in G H; do
  [ "$(left_min)" -gt 60 ] || { log "DEADLINE: stage $k not started"; [ $k = H ] && python3 experiments/day_1206/report_h.py notstarted 0 > /dev/null; continue; }
  log "== stage_$k start"; bash $Q6/stage_$k.sh > $Q6/stage_$k.console 2>&1; log "== stage_$k end (exit $?)"
done
log "AFTER-QUEUE DONE"
# appended 12-03 (user request): conditional stage I after H (gate and per-gear deadline checks inside stage_I.sh)
if [ -f $Q6/STOP ] || [ "$(left_min)" -le 60 ]; then log "stage I not started (deadline or STOP)"; python3 experiments/day_1206/report_i.py > /dev/null
else log "== stage_I start"; bash $Q6/stage_I.sh > $Q6/stage_I.console 2>&1; log "== stage_I end (exit $?)"; fi
log "AFTER-QUEUE + I DONE"
