# 12-07 S-grasp stage helpers (user request 12-07 night): all GPU work by 12-07 15:30, S-grasp training until 14:00.
source ~/shelf_retrieval/experiments/day_1207/lib8.sh
DL=$(date -d "2026-12-07 15:30" +%s); TL=$(date -d "2026-12-07 14:00" +%s)
# hpgC <gear> <hybrid|rlonly|record> <seed> <insert ckpt> <out.pt> <carry ckpt> [VAR=val ...]: hpg (lib3) with the carry checkpoint given
# (task id stays the gear's carry env: same observations); refuses to start within 8 min of the deadline (one run ~2-3 min).
hpgC() { local g=$1 M=$2 S=$3 I=$4 O=$5 CK=$6; shift 6; [ -f $O ] && return 0
  [ "$(left_min)" -gt 8 ] || { log "DEADLINE: skipped hpgC $g $M $S -> $O"; return 1; }
  local T C R="" A="--after bridge_rl --joint_steps 0" RO; read T C <<< "$(carry_of $g)"; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
  if [ $M = rlonly ]; then RO=$(ro_of $g); A="--after reorient_rl --reorient $RO $ROARGS"; fi
  env $R HYB_PLANNER=v2 HYB_GEAR=$g HYB_MODE=$M HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "$@" \
    timeout 1500 python -u scripts/curobo/hybrid_pipe.py --fk_dir scripts/pipeline --seed $S --num_envs 256 --carry $CK --insert $I --headless $A \
    --out $O > ${O%.pt}.out 2>&1; [ -f $O ]; }
