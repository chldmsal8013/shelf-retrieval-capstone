#!/bin/bash
# 12-09 regrasp v1 queue (user: "코드 작성하고 다음 실행해줘"). small hybrid, adopted 12-09 chain (S-grasp carry model_9000, v2 planner,
# FI_hybrid insertion model_17500), 16 s episodes for both the regrasp and the baseline (user decision 12-09). One sim at a time.
#  0. smoke: 16 envs, REGRASP=1 gate 60, 16 s
#  1. seed 42: baseline 16 s, regrasp gate 60, regrasp gate 45
#  2. if a gate beats the baseline on seed 42: that gate and the baseline on 7 / 123 / 1001 / 2002; adopt only if the 5-seed mean is higher
#     (the gate is chosen on seed 42 only, so 7 / 123 are also reported apart from 1001 / 2002)
# Report experiments/2026-12-09_regrasp_v1.md.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1208/lib10.sh
O=experiments/regrasp/runs; mkdir -p $O; LG=experiments/regrasp/queue.log; lg() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a $LG; }
CK=$(cat experiments/day_1207/carry_small_rlonly.txt); read HP HPL HI HA < experiments/day_1208/adopted_small.txt; read T C <<< "$(carry_of small)"
run() { local s=$1 NE=$2 OUT=$3; shift 3; [ -f $OUT ] && return 0
  env RAMP=25 RAMP_FROM=0.63 HYB_PLANNER=v2 HYB_GEAR=small HYB_MODE=hybrid HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep "$@" \
    timeout 2000 python -u experiments/regrasp/run_regrasp.py --fk_dir scripts/pipeline --seed $s --num_envs $NE --carry $CK --insert $HI --headless \
    --after bridge_rl --joint_steps 0 --episode_s 16 --out $OUT > ${OUT%.pt}.out 2>&1; }
sv() { python3 -c "import torch,sys; print(round(100*float(torch.load(sys.argv[1],weights_only=False)['seated'].float().mean()),2))" $1; }
rgl() { grep -h "^REGRASP tried" ${1%.pt}.out | cut -c1-230; }
lg "REGRASP v1 start (carry $(basename $CK), insertion $(basename $HI), 16 s)"
run 42 16 $O/smoke_rg60.pt REGRASP=1 REGRASP_DEG=60
[ -f $O/smoke_rg60.pt ] || { lg "smoke FAILED (see $O/smoke_rg60.out)"; tail -30 $O/smoke_rg60.out >> $LG; exit 1; }
lg "smoke OK: seated $(sv $O/smoke_rg60.pt) % | $(rgl $O/smoke_rg60.pt)"
run 42 256 $O/base16_s42.pt; lg "baseline 16 s seed 42: $(sv $O/base16_s42.pt) %"
for d in 60 45; do run 42 256 $O/rg${d}_s42.pt REGRASP=1 REGRASP_DEG=$d; lg "regrasp gate $d seed 42: $(sv $O/rg${d}_s42.pt) % | $(rgl $O/rg${d}_s42.pt)"; done
B0=$(sv $O/base16_s42.pt); BD=$(for d in 60 45; do echo "$(sv $O/rg${d}_s42.pt) $d"; done | sort -rn | head -1)
read BV BG <<< "$BD"
if python3 -c "import sys; sys.exit(0 if $BV > $B0 else 1)"; then
  lg "gate $BG ($BV %) > baseline ($B0 %) on seed 42 -> 4 more seeds"
  for s in 7 123 1001 2002; do run $s 256 $O/base16_s$s.pt; run $s 256 $O/rg${BG}_s$s.pt REGRASP=1 REGRASP_DEG=$BG
    lg "seed $s: baseline $(sv $O/base16_s$s.pt) % | regrasp $(sv $O/rg${BG}_s$s.pt) % | $(rgl $O/rg${BG}_s$s.pt)"; done
  echo $BG > $O/gate.txt
else lg "no gate beats the baseline on seed 42 (best $BG: $BV % vs $B0 %) -> stop, 5 seeds not run"; fi
python3 experiments/regrasp/report_rg.py > /dev/null 2> $O/report.err; lg "REGRASP v1 DONE -> experiments/2026-12-09_regrasp_v1.md"
