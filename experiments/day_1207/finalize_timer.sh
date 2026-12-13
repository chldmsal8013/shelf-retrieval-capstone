#!/bin/bash
# user 12-07 11:00: the wrap-up by 17:00 at the latest. If finalize.sh has not started by 17:00 (lock), run it without the S-grasp
# completion step (SKIP_S2=1); if it is already running or done, the lock makes this a no-op.
while [ $(date +%s) -lt $(date -d "2026-12-07 17:00" +%s) ]; do sleep 30; done
SKIP_S2=1 bash ~/shelf_retrieval/experiments/day_1207/finalize.sh "17:00"
