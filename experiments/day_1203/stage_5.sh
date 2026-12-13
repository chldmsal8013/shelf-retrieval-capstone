#!/bin/bash
# stage 5 (user item 5): final comparison table + per-gear side-by-side videos (all-RL left, hybrid right; seed 42, envs 0-3, stage labels).
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
V=final_videos/final_1207; mkdir -p $V/raw
CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
rate() { python3 - "$@" <<'PY'
import json, sys
f, key = sys.argv[1], sys.argv[2]
try:
    js = json.load(open(f)); r = next(v for k, v in js.items() if v and k.startswith(key))
    print(f"{r['mean']:.1f}%_(5시드:_{'/'.join(str(x) for x in r['per'])})")
except Exception: print("?")
PY
}
for g in large medium small; do
  XV=()
  case $g in large) J=experiments/hybrid_v2/compare.json; HI=$M9200
    [ -f experiments/hybrid_v2/compare_v1first.json ] && { J=experiments/hybrid_v2/compare_v1first.json; XV=(V2_V1FIRST=1); };;  # stage 4 planner (decided 12-03 05:20)
    *) J=experiments/hybrid_$g/compare.json; HI=$(cat experiments/hybrid_$g/best.txt 2>/dev/null);; esac
  [ -f "$J" ] && [ -f "$HI" ] || { log "5 video $g skipped (no comparison / hybrid insertion)"; continue; }
  AI=$(ins_allrl_of $g); RA=$(rate $J all-RL); RH=$(rate $J "hybrid v2")
  hpg $g rlonly 42 $AI $V/raw/${g}_allrl_s42.pt -- --video $V/raw/${g}_allrl_s42.mp4 --video_allrl --video_every 2 --show 0 1 2 3 $CAM \
    --label "$g 전체 RL: 집기 → 세우기 → 삽입 (모두 RL) | 성공률 ${RA//_/ } | seed 42"
  hpg $g hybrid 42 $HI $V/raw/${g}_hybrid_s42.pt "${XV[@]}" -- --video $V/raw/${g}_hybrid_s42.mp4 --video_allrl --video_every 2 --show 0 1 2 3 $CAM \
    --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | 성공률 ${RH//_/ } | seed 42"
  if [ -f $V/raw/${g}_allrl_s42.mp4 ] && [ -f $V/raw/${g}_hybrid_s42.mp4 ]; then
    python3 experiments/hybrid_gears/make_sbs.py $V/raw/${g}_allrl_s42.mp4 $V/raw/${g}_hybrid_s42.mp4 $V/${g}_allrl_vs_hybrid.mp4 \
      "전체 RL  ${RA//_/ }" "하이브리드 (RL + cuRobo + RL)  ${RH//_/ }" "$g gear: 전체 RL vs 하이브리드 (같은 seed 42, 같은 env 0-3)" >> $V/video.log 2>&1
    log "5 video $g -> $V/${g}_allrl_vs_hybrid.mp4"
  else log "5 video $g: a raw video is missing (see $V/raw/*.out)"; fi
done
python3 experiments/hybrid_gears/make_final.py experiments/$(date +%F)_final_comparison.md > /dev/null 2> experiments/day_1203/final.err
log "5 final table -> experiments/$(date +%F)_final_comparison.md"
log "STAGE 5 DONE"
