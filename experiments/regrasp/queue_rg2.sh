#!/bin/bash
# 12-10 regrasp v2 queue (user: "2차 버전 코드 작성하고 실행해줘"). small hybrid, adopted chain, 16 s, same as queue_rg.sh but
# run_regrasp2.py (put down low, top-down grasp with cuRobo). 0: smoke 16 envs; seed 42 at 256; if above the 16 s baseline (52.3 %),
# seeds 7 / 123 / 1001 / 2002 (baselines exist from v1). Report experiments/2026-12-10_regrasp_v2.md.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1208/lib10.sh
O=experiments/regrasp/runs; LG=experiments/regrasp/queue.log; lg() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a $LG; }
CK=$(cat experiments/day_1207/carry_small_rlonly.txt); read HP HPL HI HA < experiments/day_1208/adopted_small.txt; read T C <<< "$(carry_of small)"
run() { local s=$1 NE=$2 OUT=$3; shift 3; [ -f $OUT ] && return 0
  env RAMP=25 RAMP_FROM=0.63 HYB_PLANNER=v2 HYB_GEAR=small HYB_MODE=hybrid HYB_SPEED=0.5 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep REGRASP2=1 "$@" \
    timeout 2400 python -u experiments/regrasp/run_regrasp2.py --fk_dir scripts/pipeline --seed $s --num_envs $NE --carry $CK --insert $HI --headless \
    --after bridge_rl --joint_steps 0 --episode_s 16 --out $OUT > ${OUT%.pt}.out 2>&1; }
sv() { python3 -c "import torch,sys; print(round(100*float(torch.load(sys.argv[1],weights_only=False)['seated'].float().mean()),2))" $1; }
rgl() { grep -h "^REGRASP2 tried" ${1%.pt}.out | cut -c1-330; }
lg "REGRASP v2 start (rotate flat by cuRobo, pull-back release, grasp tilt 12 deg, regrasp paths at speed 1)"
run 42 16 $O/smoke2.pt
[ -f $O/smoke2.pt ] || { lg "v2 smoke FAILED (see $O/smoke2.out)"; grep -n "Error\|Traceback\|line [0-9]" $O/smoke2.out | tail -8 >> $LG; exit 1; }
lg "v2 smoke OK: seated $(sv $O/smoke2.pt) % | $(rgl $O/smoke2.pt)"
run 42 256 $O/rg2_s42.pt; [ -f $O/rg2_s42.pt ] || { lg "v2 seed 42 FAILED"; exit 1; }
lg "v2 seed 42: $(sv $O/rg2_s42.pt) % (baseline 16 s 52.34, v1 55.47) | $(rgl $O/rg2_s42.pt)"
if python3 -c "import sys; sys.exit(0 if $(sv $O/rg2_s42.pt) > 52.34 else 1)"; then
  for s in 7 123 1001 2002; do run $s 256 $O/rg2_s$s.pt; lg "v2 seed $s: $(sv $O/rg2_s$s.pt) % (baseline $(sv $O/base16_s$s.pt)) | $(rgl $O/rg2_s$s.pt)"; done
else lg "v2 not above the baseline on seed 42 -> 5 seeds not run"; fi
lg "REGRASP v2 DONE"
