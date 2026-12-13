#!/bin/bash
# 12-05 queue after the reboot (user plan 12-05 ~15:00), one script, stages strictly one after another (no SIGSTOP; each stage's end and
# exit code from bash's return value, written to queue.log):
#   K42 (stage_K42.sh: smoke 16 envs -> seed 42 -> one video) -> H (stage_H.sh) -> I-medium (stage_I_med.sh, runs only if H passes the
#   +2-point gate) -> G2 (stage_G2.sh: 6 adopted models at 20 deg / 0.326, 5 seeds) -> K rest (stage_K.sh: finished runs are skipped,
#   adds seeds 7 / 123 / 1001 / 2002). I-small and J: not run (시간 부족으로 미실행, written to their reports).
# Deadline rules are the stages' own (no stage starts if its 5-seed evaluation cannot end before 12-06 20:00; training ends by 17:00).
# Watchdog: heartbeat.log every hour (stage, training iteration or latest run), queue.log line if GPU utilization stays 0 % for 30 min
# without a stage change; final_extra.py (final-table additions) rerun every 5 min and after each stage. A STOP file stops before the next stage.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval
source experiments/day_1206/lib7.sh
R=$Q6/R; mkdir -p $R; HB=$Q6/heartbeat.log; echo start > $R/stage
progress() { local f; f=$(find $Q6 -name train_console.log -mmin -10 2>/dev/null | head -1)
  if [ -n "$f" ]; then echo "학습 ${f#$Q6/} iteration $(tail -c 300000 $f | grep -a -o 'Learning iteration [0-9]*/[0-9]*' | tail -1 | cut -d' ' -f3)"; return; fi
  f=$(find $Q6 -name "*.out" -mmin -60 -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
  [ -n "$f" ] && echo "최근 실행 ${f#$Q6/}" || echo "최근 1시간 실행 파일 없음"; }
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
    [ $((n % 5)) = 0 ] && python3 experiments/day_1206/final_extra.py > /dev/null 2>&1
    n=$((n + 1)); sleep 60
  done; }
watchdog & WD=$!
run_stage() { local k=$1 f=$2 rc; [ -f $Q6/STOP ] && { log "R: STOP file, $k not started"; return 9; }
  echo $k > $R/stage; log "== R $k start"; bash $f > $Q6/stage_${k}_r.console 2>&1; rc=$?
  log "== R $k end (exit $rc)"; python3 experiments/day_1206/final_extra.py > /dev/null 2>&1; return $rc; }
log "QUEUE-R start after reboot (python $(which python), driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader)): K42 -> H -> I-medium (gate) -> G2 -> K rest"
run_stage K42 $Q6/stage_K42.sh
[ -f $Q6/K/runs/small_s42.state.pt ] && python3 experiments/three_gears/seq3_report.py $Q6/K/runs experiments/$(date +%F)_three_gears.md \
  "진행 중: seed 42만 (smoke OK); 나머지 4시드는 큐 끝(G2 다음)에서 시간이 되면" 42 > /dev/null 2>&1
run_stage H $Q6/stage_H.sh
run_stage I_med $Q6/stage_I_med.sh
mkdir -p $Q6/J; echo "skip: 시간 부족으로 미실행 (12-05 재부팅 후 일정 재조정, 사용자 결정)" > $Q6/J/gate.txt; python3 experiments/day_1206/report_j.py > /dev/null 2>&1
log "J: 시간 부족으로 미실행 (user decision 12-05), report written"
run_stage G2 $Q6/stage_G2.sh
run_stage K_rest $Q6/stage_K.sh
echo END > $R/stage; wait $WD; python3 experiments/day_1206/final_extra.py > /dev/null 2>&1
log "QUEUE-R DONE"
