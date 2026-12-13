#!/bin/bash
# 12-01 user rule: if V2 has 0 % success when it stops (~04:20), train V3 from V2's last checkpoint (max 3 h), then post_ro_v3.sh.
# Also: after V2's own post-run (post_ro_v2.sh) is done, run the hand-over modes end to end for V2's chosen checkpoint (e2e_v2).
cd ~/shelf_retrieval; R=experiments/reorient; V2MON=3252377
while kill -0 $V2MON 2>/dev/null; do sleep 30; done
MAXS=$(grep -oE "SUCCESS +[0-9.]+" $R/progress.log | awk '{print $2}' | sort -g | tail -1)
echo "[$(date '+%H:%M')] V2 stopped; best held-out success $MAXS %" >> $R/auto_v3.log
if awk "BEGIN{exit !($MAXS == 0)}"; then
  $R/start_ro_v3.sh $V2MON v1 3.0
  sleep 5; MON=$(tail -1 $R/pids.txt | awk '{print $5}'); echo "[$(date '+%H:%M')] V3 started, monitor $MON" >> $R/auto_v3.log
  ( while kill -0 $MON 2>/dev/null; do sleep 60; done; sleep 30; $R/post_ro_v3.sh ) > $R/v3/post_ro_v3.out 2>&1 &
else
  echo "[$(date '+%H:%M')] V2 had successes: V3 not started" >> $R/auto_v3.log
fi
until grep -q "POST DONE" $R/post.log 2>/dev/null; do sleep 60; done
B2=$(grep "POST DONE" $R/post.log | tail -1 | grep -oE "model_[0-9]+")
RUN2=$(ls -d logs/rsl_rl/shelf_retrieval_ur5/*_reorient_v2 | tail -1)
echo "[$(date '+%H:%M')] V2 post done ($B2); hand-over modes end to end" >> $R/auto_v3.log
$R/pipe_modes.sh $RUN2/$B2.pt $R/e2e_v2 "best v3sw"
echo "[$(date '+%H:%M')] e2e_v2 done" >> $R/auto_v3.log
wait
