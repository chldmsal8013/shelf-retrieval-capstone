#!/bin/bash
# K (user request 12-04): three-gear demo, large -> medium -> small in one episode with the cuRobo hybrid (experiments/three_gears/).
# Runs after J (after_queue2.sh). If H fails the +2-point gate, I and J are skipped at once and K runs in their place.
# Steps, each only if it can end before 12-06 20:00 (else 진행 중 in the report): smoke test (16 envs) -> seed 42 (256 envs) -> the other
# 4 seeds -> one video (an env with 3 of 3 on seed 42, else the env with the most) -> final_videos/final_1207/three_gears/.
# Models: per gear the adopted hybrid (adopted_<gear>.txt: planner, insertion) and the gear's carry policy (carry_of).
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
O=$Q6/K; mkdir -p $O/smoke $O/runs $O/video; RPT=experiments/$(date +%F)_three_gears.md
seq3() { local S=$1 NE=$2 D=$3 TAG=$4; shift 4; local prev="" g AP APL AI AM T C R XV
  for g in large medium small; do
    read AP APL AI AM < $Q6/adopted_$g.txt; XV=(); [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
    read T C <<< "$(carry_of $g)"; R=""; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
    local out=$D/${g}_s${S}${TAG}.pt VA=()
    [ "$TAG" = _video ] && VA=(--video $D/${g}_s${S}_video.mp4 --video_allrl --video_every 2 --show $VENV --eye -0.3225 -0.60 0.8525 --lookat 0.40 0.25 0.30 \
      --eye2 0.3375 0.3425 0.5775 --lookat2 0.0 0.62 0.36 --label "3개 기어 순서대로: $g | seed $S | env $VENV")
    if [ ! -f ${out%.pt}.state.pt ]; then
      [ "$(left_min)" -gt 30 ] || { log "K DEADLINE: $g stage seed $S not started"; return 1; }
      env $R HYB_PLANNER=v2 HYB_GEAR=$g HYB_MODE=hybrid HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "${XV[@]}" "$@" \
        SEQ_GEAR=$g SEQ_STATE=$prev SEQ_OUT=${out%.pt}.state.pt \
        timeout 3000 python -u experiments/three_gears/seq3_stage.py --fk_dir scripts/pipeline --seed $S --num_envs $NE --carry $C --insert $AI --headless \
        --after bridge_rl --joint_steps 0 "${VA[@]}" --out $out > ${out%.pt}.out 2>&1
      [ -f ${out%.pt}.state.pt ] || { log "K: $g stage seed $S failed (see ${out%.pt}.out)"; return 1; }
    fi
    log "K seed $S $g: $(grep -h '^SEQ3 RESULT' ${out%.pt}.out | cut -c1-200)"
    prev=${out%.pt}.state.pt
  done; }
log "K three-gear demo start (models: $(for g in large medium small; do echo -n "$g $(cut -d' ' -f2,3 $Q6/adopted_$g.txt | xargs -n1 basename | tr '\n' ' ')| "; done))"
STATUS="finished"
# 1. smoke test
if [ "$(left_min)" -gt 60 ]; then seq3 1 16 $O/smoke "" || { STATUS="stopped: smoke test failed (experiments/day_1206/K/smoke)"; }
else STATUS="진행 중: not started (deadline)"; fi
# 2. seed 42, 3. the other seeds (each about 3 stage runs; started only with >= 40 min left)
if [ "$STATUS" = finished ]; then
  seq3 42 256 $O/runs "" || STATUS="진행 중: seed 42 not finished before the deadline"
fi
DONE=(42)
if [ "$STATUS" = finished ]; then
  for s in 7 123 1001 2002; do
    [ "$(left_min)" -gt 40 ] || { STATUS="진행 중: seed 42$(printf ' / %s' "${DONE[@]:1}") finished, the rest not started (deadline)"; break; }
    seq3 $s 256 $O/runs "" && DONE+=($s) || { STATUS="진행 중: seed $s not finished before the deadline"; break; }
  done
fi
[ -f $O/runs/small_s42.state.pt ] && python3 experiments/three_gears/seq3_report.py $O/runs $RPT "$STATUS" "${DONE[@]}" > /dev/null
# 4. video: an env with 3 of 3 on seed 42, else the env with the most gears seated (lowest index)
if [ -f $O/runs/envs_s42.json ] && [ "$(left_min)" -gt 45 ]; then
  VENV=$(python3 -c "import json; c = json.load(open('$O/runs/envs_s42.json'))['count']; m = max(c); print(c.index(m))")
  VC=$(python3 -c "import json; c = json.load(open('$O/runs/envs_s42.json'))['count']; print(max(c))")
  log "K video: seed 42 env $VENV ($VC of 3 in the evaluation run)"
  if VIDEO_GRID=1 VIDEO_FULL=1 seq3 42 256 $O/video _video; then
    mkdir -p final_videos/final_1207/three_gears
    VT="3개 기어 순서대로 옮기기 (seed 42, env $VENV)"; [ "$VC" = 3 ] || VT="$VT - 가장 많이 꽂은 env ($VC/3)"
    python3 experiments/three_gears/make_three_video.py $VENV final_videos/final_1207/three_gears/three_gears_s42_env$VENV.mp4 "$VT" $O/video 42 >> $NL 2>&1 \
      && log "K video -> final_videos/final_1207/three_gears/three_gears_s42_env$VENV.mp4 (rerun result $(python3 -c "import torch; S = torch.load('$O/video/small_s42_video.state.pt', weights_only=False); print(sum(int(S['final_seated'][g][$VENV]) for g in ('large', 'medium', 'small')))")/3)"
  else log "K: video run not finished"; fi
elif [ -f $O/runs/envs_s42.json ]; then log "K: video not started (deadline)"; STATUS="$STATUS; video 진행 중 (deadline)"; fi
python3 experiments/three_gears/seq3_report.py $O/runs $RPT "$STATUS" "${DONE[@]}" > /dev/null 2>&1 || echo -e "# Three gears in one episode\n\n**Status:** $STATUS\n" > $RPT
log "STAGE K DONE ($STATUS) -> $RPT"
