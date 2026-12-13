#!/bin/bash
# 12-04 user requests: waits for after_queue.sh (G -> H -> I, pid given) to end, then stage J (conditional TiltComp on the small hybrid,
# same gate as I) and stage K (three-gear demo). If H fails the gate, I and J are skipped at once, so K runs in I's place.
# after_queue.sh and queue.sh are not modified. A STOP file in experiments/day_1206 stops this too.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
AP=$1; while kill -0 $AP 2>/dev/null; do sleep 60; done
[ -f $Q6/STOP ] && { log "STOP file, J / K not started"; exit 0; }
log "AFTER-QUEUE2 start (J, then K)"
for k in J K; do
  [ "$(left_min)" -gt 30 ] || { log "DEADLINE: stage $k not started"; [ $k = J ] && python3 experiments/day_1206/report_j.py > /dev/null; continue; }
  log "== stage_$k start"; bash $Q6/stage_$k.sh > $Q6/stage_$k.console 2>&1; log "== stage_$k end (exit $?)"
done
log "AFTER-QUEUE2 DONE"
