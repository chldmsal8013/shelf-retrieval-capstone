#!/bin/bash
# 12-03 user items ① / ② (run after the 12-06 queue): lib6 + hpgR = hpg (lib3) run through experiments/day_1206/relsweep_pipe.py
# (REL_TILT / REL_ZMIN auto-release options; defaults = hybrid_pipe.py unchanged), with hpg6's deadline check.
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
hpgR() { local g=$1 M=$2 S=$3 I=$4 O=$5; shift 5; [ -f $O ] && return; [ "$(left_min)" -gt 50 ] || { log "DEADLINE: skipped hpgR $g $M $S -> $O"; return 1; }
  local T C R="" EV=() X=()
  read T C <<< "$(carry_of $g)"; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do EV+=("$1"); shift; done; [ "$1" = "--" ] && shift; X=("$@")
  local A="--after bridge_rl --joint_steps 0"
  if [ $M = rlonly ]; then local RO; RO=$(ro_of $g); A="--after reorient_rl --reorient $RO $ROARGS"; fi
  env $R HYB_PLANNER=v2 HYB_GEAR=$g HYB_MODE=$M HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "${EV[@]}" \
    timeout 3000 python -u experiments/day_1206/relsweep_pipe.py --fk_dir scripts/pipeline --seed $S --num_envs 256 --carry $C --insert $I --headless $A "${X[@]}" \
    --out $O > ${O%.pt}.out 2>&1; }
