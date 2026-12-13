#!/bin/bash
# 12-06 GPU queue (user plan 12-03 ~20:30, deadline 12-06 20:00). One sim at a time.
#  0. success-pair videos (user request 12-03 ~20:40, before B): experiments/day_1203/success_pair.sh
#  then stage_<k>.sh for k in B E_small E_large E_medium D5, each read when it starts (a missing one is waited for until the file,
#  stage_<k>.skip or STOP appears). No stage starts after the deadline.
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
log "QUEUE6 start"
log "== success_pair start"; bash experiments/day_1203/success_pair.sh > $Q6/success_pair.console 2>&1; log "== success_pair exit $? ($(cat final_videos/final_1207/success_pair/chosen.txt 2>/dev/null | tr '\n' ' '))"
for k in B E_small E_large E_medium D5; do
  while [ ! -f $Q6/stage_$k.sh ] && [ ! -f $Q6/stage_$k.skip ] && [ ! -f $Q6/STOP ]; do sleep 60; done
  [ -f $Q6/STOP ] && { log "STOP file, queue ends before stage $k"; break; }
  [ -f $Q6/stage_$k.skip ] && { log "stage $k skipped (.skip)"; continue; }
  [ "$(left_min)" -gt 60 ] || { log "DEADLINE: stage $k not started"; break; }
  log "== stage_$k start"; bash $Q6/stage_$k.sh > $Q6/stage_$k.console 2>&1; log "== stage_$k end (exit $?)"
done
log "QUEUE6 DONE"
