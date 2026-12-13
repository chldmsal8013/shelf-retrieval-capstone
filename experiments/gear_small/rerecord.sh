#!/bin/bash
# 12-02: re-record the small hand-off states (night queue run hit CUDA OOM with 4 lanes: 9 of 12 seeds missing). 2 lanes, after the hybrid evening run.
cd ~/shelf_retrieval
while ! grep -q "HYBRID EVENING DONE" experiments/curobo_hybrid/run.log 2>/dev/null && pgrep -f run_evening.sh > /dev/null; do sleep 120; done
source experiments/night_1201/lib.sh; NL=experiments/gear_small/rerecord.log
log "re-record small hand-offs, 2 lanes"; record_handoff small 2
log "done: $(ls experiments/gear_small/record/hrec_s70??.pt | wc -l) of 12 seed files; $(grep -h merged $NL | tail -2 | tr '\n' ' ')"
log "RERECORD DONE"
