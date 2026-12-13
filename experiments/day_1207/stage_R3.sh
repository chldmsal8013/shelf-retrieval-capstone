#!/bin/bash
# 12-07 queue: all-RL three-gear demo (user request 12-06; evaluation only). usage: stage_R3.sh <full|s42>
#   full: smoke (16 envs) -> seeds 42 / 7 / 123 / 1001 / 2002 -> one video;  s42: smoke -> seed 42 -> one video (only if it ends before 13:00)
# Video env: 3 of 3 at seed 42 (prefer one that is 3 of 3 in the hybrid run too), else the env with the most seated.
# Report: experiments/2026-12-07_three_gears_allrl.md (side by side with the hybrid demo), summary experiments/day_1207/R3/summary.json.
source ~/shelf_retrieval/experiments/day_1207/lib8.sh; source experiments/three_gears/seq3_lib.sh; source experiments/three_gears/seq3_lib_rl.sh
MODE=$1; O=$Q7/R3; mkdir -p $O/smoke $O/runs $O/video; RPT=experiments/2026-12-07_three_gears_allrl.md; ST=""
rep() { python3 experiments/three_gears/seq3_report3.py $O/runs "$1" "$2" $RPT $O/summary.json > /dev/null 2>> $O/report.err; }
log "R3 ($MODE) start; all-RL models: $(for g in large medium small; do echo -n "$g ins $(basename $(cur_allrl_ins $g)) ro $(basename $(ro_of $g)) | "; done)"
NEED=$([ $MODE = full ] && echo 75 || echo 45)
if [ "$(left_min)" -lt $NEED ]; then echo "미실행: 13:00 전에 끝낼 수 없음 ($(left_min) min left)" > $O/status.txt; log "R3: DEADLINE, not started (미실행)"; rep "" "$(cat $O/status.txt)"; exit 0; fi
seq3r 1 16 $O/smoke "" || { echo "중단: smoke test 실패 ($O/smoke)" > $O/status.txt; log "R3 SMOKE FAILED ($O/smoke)"; rep "" "$(cat $O/status.txt)"; exit 1; }
log "R3 smoke OK"
SEEDS=(42); [ $MODE = full ] && SEEDS=(42 7 123 1001 2002); DONE=()
for s in "${SEEDS[@]}"; do
  [ "$(left_min)" -gt 25 ] || { ST="진행 중: 13:00 전에 끝낼 수 없어 seed $s 이후 시작 안 함"; break; }
  seq3r $s 256 $O/runs "" && DONE+=($s) || { ST="진행 중: seed $s 미완료"; break; }
done
SD=$(IFS=,; echo "${DONE[*]}"); [ -z "$ST" ] && ST="완료 (seeds $SD)"; [ $MODE = s42 ] && ST="$ST; J-medium 채택으로 seed 42만"
echo "$ST" > $O/status.txt; rep "$SD" "$ST"; log "R3 report -> $RPT ($ST)"
if [ -f $O/runs/small_s42.state.pt ] && [ "$(left_min)" -gt 25 ]; then
  read VENV VC <<< "$(python3 -c "
import json; d = json.load(open('$O/summary.json')); c = d['allrl']['cnt42']; b = d['both3_s42']
e = b[0] if b else c.index(max(c)); print(e, c[e])")"
  log "R3 video: seed 42 env $VENV ($VC of 3 in the evaluation run)"
  if VIDEO_GRID=1 VIDEO_FULL=1 R3_MIN_LEFT=12 seq3r 42 256 $O/video _video; then
    VT="전체 RL: 3개 기어 순서대로 옮기기 (seed 42, env $VENV)"; [ "$VC" = 3 ] || VT="$VT - 가장 많이 꽂은 env ($VC/3)"
    V=final_videos/final_1207/three_gears/allrl_three_gears_s42_env$VENV.mp4
    python3 experiments/three_gears/make_three_video2.py $VENV $V "$VT" $O/video 42 large,medium,small >> $O/video.log 2>&1 && echo $V > $O/video.txt && log "R3 video -> $V" || log "R3 video not made"
  else log "R3: video run not finished"; fi
else log "R3: no video (seed 42 missing or deadline)"; fi
rep "$SD" "$ST"; log "STAGE R3 DONE ($ST)"
