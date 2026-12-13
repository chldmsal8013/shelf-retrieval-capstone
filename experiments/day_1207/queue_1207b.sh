#!/bin/bash
# 12-07 queue, second part (user request 12-06 night): waits for queue_1207.sh (pid $1; J-large -> J-medium -> I-small -> J-small, J-small
# skipped if J-medium was not adopted) to end, then the all-RL three-gear demo R3 (J-medium not adopted: smoke -> 5 seeds -> video;
# adopted: smoke -> seed 42 -> video, only if it ends before 13:00), then finalize.sh. finalize.sh also runs at 13:00 if the queue is
# still going (once, lock). No SIGSTOP; stage end by exit code; heartbeat.log every hour; GPU-idle watchdog.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1207/lib8.sh
QP=$1; R=$Q7/Rb; mkdir -p $R; HB=$Q7/heartbeat.log
log "QUEUE-1207b start: waits for queue_1207.sh ($QP), then R3 -> finalize; finalize also at 13:00"
( while [ $(date +%s) -lt $DL ]; do sleep 30; done; bash experiments/day_1207/finalize.sh "13:00" ) & TIMER=$!
while kill -0 $QP 2>/dev/null; do sleep 60; done
log "QUEUE-1207b: queue_1207.sh ended"
progress() { local f; f=$(find $Q7 -name "*.out" -mmin -60 -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
  [ -n "$f" ] && echo "최근 실행 ${f#$Q7/}" || echo "최근 1시간 실행 파일 없음"; }
watchdog() { local idle=0 last=0 prev="" warned=0 st u
  while true; do
    st=$(cat $R/stage 2>/dev/null); [ "$st" = END ] && break
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ "$st" != "$prev" ] && { idle=0; warned=0; prev=$st; }
    if [ "$u" = 0 ]; then idle=$((idle + 1)); else idle=0; warned=0; fi
    if [ $idle -ge 30 ] && [ $warned = 0 ]; then log "WATCHDOG: GPU utilization 0 % for 30 min, stage unchanged ($st; $(progress))"
      echo "[$(date '+%m-%d %H:%M')] WATCHDOG: GPU 0 % 30분, 단계 변화 없음 ($st)" >> $HB; warned=1; fi
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then echo "[$(date '+%m-%d %H:%M')] 살아 있음 | 단계 $st | $(progress) | GPU ${u:-조회 실패} %" >> $HB; last=$(date +%s); fi
    sleep 60
  done; }
if grep -q "^adopted" $Q7/J_medium/status.txt 2>/dev/null; then M=s42; else M=full; fi
echo R3 > $R/stage; watchdog & WD=$!
log "== Q7 R3 start (mode $M: J-medium $(head -c 60 $Q7/J_medium/status.txt 2>/dev/null))"
bash experiments/day_1207/stage_R3.sh $M > $Q7/stage_R3.console 2>&1; rc=$?
log "== Q7 R3 end (exit $rc)"
echo END > $R/stage; wait $WD
kill $TIMER 2>/dev/null
bash experiments/day_1207/finalize.sh "queue end"
log "QUEUE-1207b DONE"
