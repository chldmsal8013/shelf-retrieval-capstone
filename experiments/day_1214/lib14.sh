# 12-14 helpers: adopted chains of experiments/day_1211, evaluated through experiments/day_1214 runners. One sim at a time.
cd ~/shelf_retrieval; source ~/.venv/isaac/bin/activate; source experiments/day_1203/lib3.sh
Q14=experiments/day_1214; NL=$Q14/queue.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a $NL; }
gpu_busy() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -e gnome-remote-desktop -e rustdesk | grep -q .; }
# hyb_eval <runner.py> <gear> <seed> <out.pt> [VAR=val ...]: the adopted hybrid chain of day_1211 (carry, planner, insertion)
hyb_eval() { local RUN=$1 g=$2 s=$3 O=$4; shift 4; [ -f $O ] && return 0
  local P PL I M T C R="" X=(); read P PL I M < experiments/day_1211/adopted_$g.txt; I=${HYB_INS:-$I}; read T C <<< "$(carry_of $g)"
  [ $g = small ] && { R="RAMP=25 RAMP_FROM=0.63"; C=$(cat experiments/day_1211/carry_small_hybrid.txt); }
  [ "$PL" = v1f ] && X=(V2_V1FIRST=1)
  env $R HYB_PLANNER=v2 HYB_GEAR=$g HYB_MODE=hybrid HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep "${X[@]}" "$@" \
    timeout 1500 python -u $RUN --fk_dir scripts/pipeline --seed $s --num_envs 256 --carry $C --insert $I --headless \
    --after bridge_rl --joint_steps 0 --out $O > ${O%.pt}.out 2>&1; [ -f $O ]; }
