#!/bin/bash
# 12-05 (user decision ~16:00): new order after H. queue_r.sh (pid $1) keeps running H; a STOP file (created by the caller) makes
# it skip I_med / G2 / K_rest after H (it still writes the J report). When queue_r.sh has exited, this removes STOP and runs
#   K2 (medium -> large -> small, seed 42) -> I-medium (gate) -> G2 -> K rest (better order of K / K2)
# one after another (exit codes to queue.log), with the same watchdog / heartbeat / final_extra as queue_r.sh.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval
source experiments/day_1206/lib7.sh
QP=$1; R=$Q6/R; HB=$Q6/heartbeat.log
log "QUEUE-R2 waiting for queue_r.sh ($QP) to finish H (then K2 -> I-medium -> G2 -> K rest)"
while kill -0 $QP 2>/dev/null; do sleep 30; done
rm -f $Q6/STOP; log "QUEUE-R2 start (STOP removed)"; echo start2 > $R/stage
progress() { local f; f=$(find $Q6 -name train_console.log -mmin -10 2>/dev/null | head -1)
  if [ -n "$f" ]; then echo "학습 ${f#$Q6/} iteration $(tail -c 300000 $f | grep -a -o 'Learning iteration [0-9]*/[0-9]*' | tail -1 | cut -d' ' -f3)"; return; fi
  f=$(find $Q6 -name "*.out" -mmin -60 -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
  [ -n "$f" ] && echo "최근 실행 ${f#$Q6/}" || echo "최근 1시간 실행 파일 없음"; }
watchdog() { local idle=0 last=0 prev="" warned=0 st u n=0
  while true; do
    st=$(cat $R/stage 2>/dev/null); [ "$st" = END2 ] && break
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ "$st" != "$prev" ] && { idle=0; warned=0; prev=$st; }
    if [ "$u" = 0 ]; then idle=$((idle + 1)); else idle=0; warned=0; fi
    if [ $idle -ge 30 ] && [ $warned = 0 ]; then log "WATCHDOG: GPU utilization 0 % for 30 min, stage unchanged ($st; $(progress))"
      echo "[$(date '+%m-%d %H:%M')] WATCHDOG: GPU 0 % 30분, 단계 변화 없음 ($st)" >> $HB; warned=1; fi
    [ -z "$u" ] && [ $((n % 30)) = 0 ] && log "WATCHDOG: nvidia-smi query failed (stage $st)"
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then echo "[$(date '+%m-%d %H:%M')] 살아 있음 | 단계 $st | $(progress) | GPU ${u:-조회 실패} %" >> $HB; last=$(date +%s); fi
    [ $((n % 5)) = 0 ] && python3 experiments/day_1206/final_extra.py > /dev/null 2>&1
    n=$((n + 1)); sleep 60
  done; }
watchdog & WD=$!
run_stage() { local k=$1 f=$2 rc; [ -f $Q6/STOP ] && { log "R2: STOP file, $k not started"; return 9; }
  echo $k > $R/stage; log "== R2 $k start"; bash $f > $Q6/stage_${k}_r2.console 2>&1; rc=$?
  log "== R2 $k end (exit $rc)"; python3 experiments/day_1206/final_extra.py > /dev/null 2>&1; return $rc; }
run_stage K2 $Q6/stage_K2.sh
run_stage I_med $Q6/stage_I_med.sh
run_stage G2 $Q6/stage_G2.sh
run_stage K_rest $Q6/stage_K_rest2.sh
echo END2 > $R/stage; wait $WD; python3 experiments/day_1206/final_extra.py > /dev/null 2>&1
log "QUEUE-R2 DONE"
