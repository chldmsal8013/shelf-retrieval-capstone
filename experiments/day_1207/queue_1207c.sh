#!/bin/bash
# 12-07 queue, second part (user request 12-07 night; replaces queue_1207b.sh, whose R3 / three-gear work was dropped): waits for
# queue_1207.sh (pid $1: J-medium -> I-small -> J-small skipped) to end, then S-grasp (stage_S.sh), then finalize.sh. finalize.sh also runs
# at 15:30 if the queue is still going (once, lock). All GPU work by 15:30. No SIGSTOP; stage end by exit code; heartbeat.log every hour.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1207/lib9.sh
QP=$1; R=$Q7/Rc; mkdir -p $R; HB=$Q7/heartbeat.log
log "QUEUE-1207c start: waits for queue_1207.sh ($QP), then S_grasp -> finalize; finalize also at 15:30"
( while [ $(date +%s) -lt $DL ]; do sleep 30; done; bash experiments/day_1207/finalize.sh "15:30" ) & TIMER=$!
while kill -0 $QP 2>/dev/null; do sleep 60; done
log "QUEUE-1207c: queue_1207.sh ended"
progress() { local f; f=$Q7/S_grasp/train/train_console.log
  if [ -f $f ] && [ -n "$(find $f -mmin -10)" ]; then echo "학습 S_grasp iteration $(tail -c 300000 $f | grep -a -o 'Learning iteration [0-9]*/[0-9]*' | tail -1 | cut -d' ' -f3)"; return; fi
  f=$(find $Q7 -name "*.out" -mmin -60 -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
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
echo S_grasp > $R/stage; watchdog & WD=$!
log "== Q7 S_grasp start"
bash experiments/day_1207/stage_S.sh > $Q7/stage_S.console 2>&1; rc=$?
log "== Q7 S_grasp end (exit $rc)"
echo END > $R/stage; wait $WD
kill $TIMER 2>/dev/null
bash experiments/day_1207/finalize.sh "queue end"
log "QUEUE-1207c DONE"
