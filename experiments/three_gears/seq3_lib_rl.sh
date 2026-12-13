#!/bin/bash
# 12-06: all-RL three-gear demo (source after experiments/day_1207/lib8.sh). Same as seq3o (seq3_lib.sh) with the all-RL chain per gear:
# carry (carry_of) -> Reorient (ro_of: large Reorient V3, medium reorient_medium, small reorient_best) -> all-RL insertion adopted at run
# time (cur_allrl_ins: experiments/day_1207/adopted_allrl_<g>.txt, else the 12-06 one). Order large -> medium -> small (ORDER to change).
# usage: [VENV=<env>] seq3r <seed> <num_envs> <dir> <tag: "" or _video> [extra env assignments]
seq3r() { local S=$1 NE=$2 D=$3 TAG=$4; shift 4; local prev="" g T C R RO AI
  for g in ${ORDER:-large medium small}; do
    AI=$(cur_allrl_ins $g); RO=$(ro_of $g); read T C <<< "$(carry_of $g)"; R=""; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
    local out=$D/${g}_s${S}${TAG}.pt VA=()
    [ "$TAG" = _video ] && VA=(--video $D/${g}_s${S}_video.mp4 --video_allrl --video_every 2 --show $VENV --eye -0.3225 -0.60 0.8525 --lookat 0.40 0.25 0.30 \
      --eye2 0.3375 0.3425 0.5775 --lookat2 0.0 0.62 0.36 --label "전체 RL 3개 기어 순서대로: $g | seed $S | env $VENV")
    if [ ! -f ${out%.pt}.state.pt ]; then
      [ "$(left_min)" -gt ${R3_MIN_LEFT:-20} ] || { log "R3 DEADLINE: $g stage seed $S not started"; return 1; }
      env $R HYB_GEAR=$g HYB_MODE=rlonly HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "$@" \
        SEQ_GEAR=$g SEQ_STATE=$prev SEQ_OUT=${out%.pt}.state.pt \
        timeout 3000 python -u experiments/three_gears/seq3_stage_rl.py --fk_dir scripts/pipeline --seed $S --num_envs $NE --carry $C --insert $AI --headless \
        --after reorient_rl --reorient $RO $ROARGS "${VA[@]}" --out $out > ${out%.pt}.out 2>&1
      [ -f ${out%.pt}.state.pt ] || { log "R3: $g stage seed $S failed (see ${out%.pt}.out)"; return 1; }
    fi
    log "R3 [all-RL ${ORDER:-large medium small}] seed $S $g: $(grep -h '^SEQ3 RESULT' ${out%.pt}.out | cut -c1-200)"
    prev=${out%.pt}.state.pt
  done; }
