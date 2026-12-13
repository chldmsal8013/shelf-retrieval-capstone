#!/bin/bash
# 12-10 regrasp v2b (user: "1번 고쳐서 5시드 다시 돌려줘"): rotation split into lower + rotate (regrasp2_patch.py; v2a = regrasp2_patch_v2a.py,
# results rg2_s*). Waits until no other process uses the GPU (one sim at a time; 12-10 15:00 another IsaacLab job held 15 GB),
# then smoke 16 envs and all 5 seeds at 256 (16 s), outputs rg2b_*.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1208/lib10.sh
O=experiments/regrasp/runs; LG=experiments/regrasp/queue.log; lg() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a $LG; }
gpu_busy() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v gnome-remote-desktop | grep -q .; }
lg "REGRASP v2b queued: waiting for the GPU"
while gpu_busy; do sleep 120; done
lg "REGRASP v2b start (GPU free)"
CK=$(cat experiments/day_1207/carry_small_rlonly.txt); read HP HPL HI HA < experiments/day_1208/adopted_small.txt; read T C <<< "$(carry_of small)"
run() { local s=$1 NE=$2 OUT=$3; shift 3; [ -f $OUT ] && return 0
  env RAMP=25 RAMP_FROM=0.63 HYB_PLANNER=v2 HYB_GEAR=small HYB_MODE=hybrid HYB_SPEED=0.5 BASE3AX=1 BASE3AX_AXLE=small TASK=$T GEAR=keep REGRASP2=1 "$@" \
    timeout 2400 python -u experiments/regrasp/run_regrasp2.py --fk_dir scripts/pipeline --seed $s --num_envs $NE --carry $CK --insert $HI --headless \
    --after bridge_rl --joint_steps 0 --episode_s 16 --out $OUT > ${OUT%.pt}.out 2>&1; }
sv() { python3 -c "import torch,sys; print(round(100*float(torch.load(sys.argv[1],weights_only=False)['seated'].float().mean()),2))" $1; }
rgl() { grep -h "^REGRASP2 tried" ${1%.pt}.out | cut -c1-400; }
run 42 16 $O/smoke2b.pt
[ -f $O/smoke2b.pt ] || { lg "v2b smoke FAILED (see $O/smoke2b.out)"; grep -n "Error\|Traceback\|line [0-9]" $O/smoke2b.out | tail -8 >> $LG; exit 1; }
lg "v2b smoke OK: seated $(sv $O/smoke2b.pt) % | $(rgl $O/smoke2b.pt)"
for s in 42 7 123 1001 2002; do run $s 256 $O/rg2b_s$s.pt; lg "v2b seed $s: $(sv $O/rg2b_s$s.pt) % (baseline $(sv $O/base16_s$s.pt), v2a $(sv $O/rg2_s$s.pt)) | $(rgl $O/rg2b_s$s.pt)"; done
lg "REGRASP v2b DONE"
