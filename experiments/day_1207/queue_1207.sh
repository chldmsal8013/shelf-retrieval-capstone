#!/bin/bash
# 12-07 queue (user request 12-06 ~15:00, deadline 12-07 13:00, training stops by 11:30): one waiter, stages one after another (no gate,
# no SIGSTOP; each stage's end judged by its exit code, logged to queue.log), heartbeat.log every hour, watchdog line if the GPU is at 0 %
# for 30 min with no stage change. J-large -> J-medium -> I-small -> J-small (stage_tc.sh). The 12-06 table / state are not changed.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval
source experiments/day_1207/lib8.sh
R=$Q7/R; mkdir -p $R; HB=$Q7/heartbeat.log
log "QUEUE-1207 start (python $(which python), deadline 12-07 13:00, training until 11:30): J-large -> J-medium -> I-small -> J-small"
progress() { local f; f=$(find $Q7 -name train_console.log -mmin -10 2>/dev/null | head -1)
  if [ -n "$f" ]; then echo "학습 ${f#$Q7/} iteration $(tail -c 300000 $f | grep -a -o 'Learning iteration [0-9]*/[0-9]*' | tail -1 | cut -d' ' -f3)"; return; fi
  f=$(find $Q7 -name "*.out" -mmin -60 -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
  [ -n "$f" ] && echo "최근 실행 ${f#$Q7/}" || echo "최근 1시간 실행 파일 없음"; }
watchdog() { local idle=0 last=0 prev="" warned=0 st u n=0
  while true; do
    st=$(cat $R/stage 2>/dev/null); [ "$st" = END ] && break
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ "$st" != "$prev" ] && { idle=0; warned=0; prev=$st; }
    if [ "$u" = 0 ]; then idle=$((idle + 1)); else idle=0; warned=0; fi
    if [ $idle -ge 30 ] && [ $warned = 0 ]; then log "WATCHDOG: GPU utilization 0 % for 30 min, stage unchanged ($st; $(progress))"
      echo "[$(date '+%m-%d %H:%M')] WATCHDOG: GPU 0 % 30분, 단계 변화 없음 ($st)" >> $HB; warned=1; fi
    [ -z "$u" ] && [ $((n % 30)) = 0 ] && log "WATCHDOG: nvidia-smi query failed (stage $st)"
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then echo "[$(date '+%m-%d %H:%M')] 살아 있음 | 단계 $st | $(progress) | GPU ${u:-조회 실패} %" >> $HB; last=$(date +%s); fi
    n=$((n + 1)); sleep 60
  done; }
echo start > $R/stage; watchdog & WD=$!
run_stage() { local k=$1 rc; shift; echo $k > $R/stage; log "== Q7 $k start"; bash experiments/day_1207/stage_tc.sh "$@" > $Q7/stage_$k.console 2>&1; rc=$?
  log "== Q7 $k end (exit $rc)"; return $rc; }
run_stage J_large J_large large Large hybrid 5
run_stage J_medium J_medium medium Medium hybrid 5
run_stage I_small I_small small Small rlonly 4
run_stage J_small J_small small Small hybrid 4
[ -f experiments/2026-12-07_final_comparison.md ] || { python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2> $Q7/final.err; log "final table (no adoption) -> experiments/2026-12-07_final_comparison.md"; }
echo END > $R/stage; wait $WD
log "QUEUE-1207 DONE"
