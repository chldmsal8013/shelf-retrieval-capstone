#!/bin/bash
# 12-04 user request: K (smoke -> seed 42 -> video) between G and H. after_queue.sh (pid $1) is stopped (SIGSTOP) by the caller while
# stage_G.sh (pid $2) keeps running; when G ends, stage_K42.sh runs, then after_queue.sh is continued (SIGCONT, always, via the EXIT
# trap) and goes on to H -> I as before; after_queue2.sh (J -> K rest) and after_queue3.sh are unchanged.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
QP=$1; GP=$2; trap "kill -CONT $QP" EXIT
log "K42 waiter: after_queue.sh ($QP) paused; K42 runs when stage_G ($GP) ends, then H"
while kill -0 $GP 2>/dev/null; do sleep 20; done
while pgrep -f "relsweep_pipe.py" > /dev/null; do sleep 10; done
if [ -f $Q6/STOP ]; then log "STOP file, K42 not started"
else log "== stage_K42 start"; bash $Q6/stage_K42.sh > $Q6/stage_K42.console 2>&1; log "== stage_K42 end (exit $?)"; fi
log "K42 waiter: continuing after_queue.sh ($QP) -> H"
