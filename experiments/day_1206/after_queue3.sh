#!/bin/bash
# 12-04 user request: keeps the final-table additions (final_extra.py: D5 confirmation-seed note, release sweep section) in
# experiments/2026-12-06_final_comparison.md while the queue may regenerate it (CPU only, every 5 min), then, once after_queue2.sh
# (pid given: J -> K) has ended and the GPU is free, stage G2 (adopted models at 20 / 0.326) if there is time. The running queue
# scripts are not modified. A STOP file in experiments/day_1206 stops G2 from starting.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
AP=$1; log "AFTER-QUEUE3 waiting for pid $AP (final-table additions kept up to date; then G2)"
while kill -0 $AP 2>/dev/null; do python3 experiments/day_1206/final_extra.py > /dev/null 2>&1; sleep 300; done
python3 experiments/day_1206/final_extra.py > /dev/null 2>&1
[ -f $Q6/STOP ] && { log "STOP file, G2 not started"; exit 0; }
if [ "$(left_min)" -gt 80 ]; then log "== stage_G2 start"; bash $Q6/stage_G2.sh > $Q6/stage_G2.console 2>&1; log "== stage_G2 end (exit $?)"
else echo "진행 중: 시작 못 함 (K 이후 마감 전 시간 부족)" > $Q6/G2/status.txt 2>/dev/null || { mkdir -p $Q6/G2; echo "진행 중: 시작 못 함 (K 이후 마감 전 시간 부족)" > $Q6/G2/status.txt; }
  log "DEADLINE: G2 not started"; python3 experiments/day_1206/final_extra.py > /dev/null 2>&1; fi
log "AFTER-QUEUE3 DONE"
