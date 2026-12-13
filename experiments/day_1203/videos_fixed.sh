#!/bin/bash
# 12-03 16:30: re-render the side-by-side videos with the same env in the same tile (VIDEO_FIXED_ORDER=1, envs 0-3 in order) and
# shorter per-half labels (the hybrid label was cut off). Runs after day_1203/queue.sh ends (one sim at a time). Stage 5's videos stay in raw/.
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
while pgrep -f day_1203/queue.sh > /dev/null; do sleep 30; done
V=final_videos/final_1207; mkdir -p $V/raw_fixed
CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
rate() { python3 - "$@" <<'PY'
import json, sys
f, key = sys.argv[1], sys.argv[2]
try:
    js = json.load(open(f)); r = next(v for k, v in js.items() if v and k.startswith(key))
    print(f"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})")
except Exception: print("?")
PY
}
for g in large medium small; do
  XV=(VIDEO_FIXED_ORDER=1)
  case $g in large) J=experiments/hybrid_v2/compare_v1first.json; HI=$M9200; XH=(VIDEO_FIXED_ORDER=1 V2_V1FIRST=1);;
    *) J=experiments/hybrid_$g/compare.json; HI=$(cat experiments/hybrid_$g/best.txt 2>/dev/null); XH=(VIDEO_FIXED_ORDER=1);; esac
  [ -f "$J" ] && [ -f "$HI" ] || { log "videos_fixed $g skipped"; continue; }
  AI=$(ins_allrl_of $g); RA=$(rate $J all-RL); RH=$(rate $J "hybrid v2")
  hpg $g rlonly 42 $AI $V/raw_fixed/${g}_allrl_s42.pt "${XV[@]}" -- --video $V/raw_fixed/${g}_allrl_s42.mp4 --video_allrl --video_every 2 --show 0 1 2 3 $CAM \
    --label "$g 전체 RL: 집기 → 세우기 → 삽입 (RL) | seed 42"
  hpg $g hybrid 42 $HI $V/raw_fixed/${g}_hybrid_s42.pt "${XH[@]}" -- --video $V/raw_fixed/${g}_hybrid_s42.mp4 --video_allrl --video_every 2 --show 0 1 2 3 $CAM \
    --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42"
  if [ -f $V/raw_fixed/${g}_allrl_s42.mp4 ] && [ -f $V/raw_fixed/${g}_hybrid_s42.mp4 ]; then
    python3 experiments/hybrid_gears/make_sbs.py $V/raw_fixed/${g}_allrl_s42.mp4 $V/raw_fixed/${g}_hybrid_s42.mp4 $V/${g}_allrl_vs_hybrid.mp4 \
      "전체 RL  $RA" "하이브리드 (RL + cuRobo + RL)  $RH" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-3)" >> $V/video.log 2>&1
    log "videos_fixed $g -> $V/${g}_allrl_vs_hybrid.mp4"
  else log "videos_fixed $g: raw video missing (see $V/raw_fixed/*.out)"; fi
done
log "VIDEOS_FIXED DONE"
