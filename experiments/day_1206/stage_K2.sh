#!/bin/bash
# K2 (user request 12-05): three-gear demo with the order medium -> large -> small (layout C, same models / rules as K), seed 42,
# 256 envs; report with the new rule next to K (experiments/2026-12-05_three_gears.md); one video if an env has 3 of 3 (new rule)
# -> final_videos/final_1207/three_gears/order_mlS_s42_env<N>.mp4. Deadline rules as K.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh; source experiments/three_gears/seq3_lib.sh
O=$Q6/K2; mkdir -p $O/runs $O/video; export ORDER="medium large small"
log "K2 (order $ORDER) start"
[ "$(left_min)" -gt 40 ] || { log "K2 DEADLINE: not started"; bash experiments/three_gears/report_all.sh "진행 중: seed 42만" 42 "진행 중: 시작 못 함 (마감)" "" > /dev/null; exit 0; }
if ! seq3o 42 256 $O/runs ""; then log "K2: seed 42 not finished"; bash experiments/three_gears/report_all.sh "진행 중: seed 42만" 42 "진행 중: seed 42 미완료" 42 > /dev/null; exit 1; fi
M2=$(seq3_counts $O/runs 42 medium,large,small); M1=$(seq3_counts $Q6/K/runs 42 large,medium,small)
log "K2 seed 42 mean count (new rule): medium->large->small $M2 vs large->medium->small $M1"
bash experiments/three_gears/report_all.sh "진행 중: seed 42만 (나머지 4시드는 큐 끝)" 42 "seed 42 완료" 42 > /dev/null; log "K2 report -> experiments/2026-12-05_three_gears.md"
N3=$(python3 -c "import json; c = json.load(open('$O/runs/envs2_s42.json'))['count']; print(c.index(3) if 3 in c else -1)")
if [ "$N3" -ge 0 ] && [ "$(left_min)" -gt 45 ]; then
  export VENV=$N3; log "K2 video: env $N3 (3 of 3 in the evaluation run)"
  if VIDEO_GRID=1 VIDEO_FULL=1 seq3o 42 256 $O/video _video; then
    mkdir -p final_videos/final_1207/three_gears; OUTV=final_videos/final_1207/three_gears/order_mlS_s42_env$N3.mp4
    python3 experiments/three_gears/make_three_video2.py $N3 $OUTV "3개 기어 순서 medium → large → small (seed 42, env $N3)" $O/video 42 medium,large,small >> $NL 2>&1 \
      && log "K2 video -> $OUTV" || log "K2: video assembly failed"
  else log "K2: video run not finished"; fi
elif [ "$N3" -lt 0 ]; then log "K2: no env with 3 of 3 (new rule), no video"; else log "K2: video not started (deadline)"; fi
log "STAGE K2 DONE"
