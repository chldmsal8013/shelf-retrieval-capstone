#!/bin/bash
# 12-05: gear-order option for the three-gear demo (source after experiments/day_1206/lib7.sh). Same stage runs as stage_K.sh's seq3,
# with the order from ORDER (default "large medium small" = the original). Each stage starts from the previous stage's state file;
# the scene patch (seq3_patch.py) does not depend on the order (layout C is drawn the same way for any order).
# usage: ORDER="medium large small" [VENV=<env>] seq3o <seed> <num_envs> <dir> <tag: "" or _video> [extra env assignments]
seq3o() { local S=$1 NE=$2 D=$3 TAG=$4; shift 4; local prev="" g AP APL AI AM T C R XV
  for g in ${ORDER:-large medium small}; do
    read AP APL AI AM < $Q6/adopted_$g.txt; XV=(); [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
    read T C <<< "$(carry_of $g)"; R=""; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
    local out=$D/${g}_s${S}${TAG}.pt VA=()
    [ "$TAG" = _video ] && VA=(--video $D/${g}_s${S}_video.mp4 --video_allrl --video_every 2 --show $VENV --eye -0.3225 -0.60 0.8525 --lookat 0.40 0.25 0.30 \
      --eye2 0.3375 0.3425 0.5775 --lookat2 0.0 0.62 0.36 --label "3개 기어 순서 ${ORDER:-large medium small}: $g | seed $S | env $VENV")
    if [ ! -f ${out%.pt}.state.pt ]; then
      [ "$(left_min)" -gt 30 ] || { log "K DEADLINE: $g stage seed $S not started"; return 1; }
      env $R HYB_PLANNER=v2 HYB_GEAR=$g HYB_MODE=hybrid HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "${XV[@]}" "$@" \
        SEQ_GEAR=$g SEQ_STATE=$prev SEQ_OUT=${out%.pt}.state.pt \
        timeout 3000 python -u experiments/three_gears/seq3_stage.py --fk_dir scripts/pipeline --seed $S --num_envs $NE --carry $C --insert $AI --headless \
        --after bridge_rl --joint_steps 0 "${VA[@]}" --out $out > ${out%.pt}.out 2>&1
      [ -f ${out%.pt}.state.pt ] || { log "K: $g stage seed $S failed (see ${out%.pt}.out)"; return 1; }
    fi
    log "K [${ORDER:-large medium small}] seed $S $g: $(grep -h '^SEQ3 RESULT' ${out%.pt}.out | cut -c1-200)"
    prev=${out%.pt}.state.pt
  done; }
# counts per env (new rule: seated at the end of its own turn AND still on its axle at the episode end) -> json; prints mean count
seq3_counts() { python3 - "$@" <<'PY'
import sys, json, torch
D, S, order = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
St = {g: torch.load(f"{D}/{g}_s{S}.state.pt", weights_only=False) for g in order}
end = St[order[-1]]["final_seated"]; c = sum((St[g]["final_seated"][g] & end[g]).long() for g in order)
json.dump({"count": c.tolist(), "rule": "own turn end & episode end"}, open(f"{D}/envs2_s{S}.json", "w")); print(round(float(c.float().mean()), 3))
PY
}
