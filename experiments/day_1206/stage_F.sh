#!/bin/bash
# F (run by stage_D5's EXIT trap): 12-06 final table -> experiments/2026-12-06_final_comparison.md; 16-env all-RL vs hybrid videos
# re-rendered (same settings as final_1207: seed 42, env 0-15, VIDEO_GRID=4, make_sbs_grid) only for gears whose adopted result changed
# (changed_gears.txt) -> final_videos/final_1207_v2/. No sim after the deadline (hpg6).
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
python3 experiments/day_1206/make_final_1206.py experiments/2026-12-06_final_comparison.md > /dev/null 2> $Q6/F_final.err
log "F final table -> experiments/2026-12-06_final_comparison.md"
V=final_videos/final_1207_v2; D=$V/raw_n16; mkdir -p $D
CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
CH=$(sort -u $Q6/changed_gears.txt 2>/dev/null | sed 's/allrl_large/large/' | sort -u | tr '\n' ' ')
log "F videos for changed gears: ${CH:-none}"
rate() { python3 -c "
import json, sys
r = json.load(open(sys.argv[1]))[sys.argv[2]]
print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")" "$1" "$2"; }
for g in $CH; do
  read AP APL AI AM < $Q6/adopted_$g.txt; XR=(VIDEO_GRID=4); XV=(VIDEO_GRID=4); [ "$APL" = v1f ] && XV+=(V2_V1FIRST=1)
  IR=$(ins_allrl_of $g); [ $g = large ] && [ -f $Q6/adopted_allrl_large.txt ] && IR=$(cut -d' ' -f2 $Q6/adopted_allrl_large.txt)
  hpg6 $g rlonly 42 $IR $D/${g}_rlonly_s42.pt "${XR[@]}" -- --video $D/${g}_rlonly_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
    --label "$g 전체 RL: 집기 → 세우기 → 삽입 (RL) | seed 42 | env 0-15"
  hpg6 $g hybrid 42 $AI $D/${g}_hybrid_s42.pt "${XV[@]}" -- --video $D/${g}_hybrid_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
    --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42 | env 0-15"
  [ -f $D/${g}_rlonly_s42.mp4 ] && [ -f $D/${g}_hybrid_s42.mp4 ] || { log "F $g: video missing (deadline?)"; continue; }
  python3 experiments/hybrid_gears/make_sbs_grid.py $D/${g}_rlonly_s42.mp4 $D/${g}_hybrid_s42.mp4 $V/${g}_allrl_vs_hybrid.mp4 \
    "전체 RL  $(rate $Q6/F/$g.json all-RL)" "하이브리드 (RL + cuRobo + RL)  $(rate $Q6/F/$g.json hybrid)" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-15)" >> $V/video.log 2>&1
  log "F $g video -> $V/${g}_allrl_vs_hybrid.mp4 (seated envs 0-15: all-RL $(python3 -c "import torch;print(torch.load('$D/${g}_rlonly_s42.pt',weights_only=False)['seated'][:16].nonzero().flatten().tolist())") hybrid $(python3 -c "import torch;print(torch.load('$D/${g}_hybrid_s42.pt',weights_only=False)['seated'][:16].nonzero().flatten().tolist())"))"
done
log "STAGE F DONE"
