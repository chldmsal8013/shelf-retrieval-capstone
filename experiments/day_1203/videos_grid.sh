#!/bin/bash
# 12-03 (user request): re-render final_videos/final_1207 all-RL vs hybrid with 8-16 envs, seed 42, envs 0..N-1 fixed in advance
# (env 0-3 kept, the rest in index order; not chosen by outcome). Same tiles / labels as before (pipe_reorient VIDEO_GRID=4: all --show
# envs, 4 columns, 'nan°' -> '–'). One sim at a time. N rule decided before running: 16 if the first 16-env run (large all-RL) takes
# <= 20 min (6 runs ~2 h), else 8 for all three gears (the first video re-rendered with 8).
# Old 4-env side-by-side videos move to final_videos/final_1207/env4/.
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
V=final_videos/final_1207; mkdir -p $V/env4
CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
rate() { python3 - "$@" <<'PY'
import json, sys
f, key = sys.argv[1], sys.argv[2]
js = json.load(open(f)); r = next(v for k, v in js.items() if v and k.startswith(key))
print(f"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})")
PY
}
render() { local g=$1 m=$2 N=$3; local D=$V/raw_n$N; mkdir -p $D; local SHOW=$(seq -s' ' 0 $((N - 1))) X=(VIDEO_GRID=4) I L
  case $g in large) J=experiments/hybrid_v2/compare_v1first.json;; *) J=experiments/hybrid_$g/compare.json;; esac
  if [ $m = rlonly ]; then I=$(ins_allrl_of $g); L="$g 전체 RL: 집기 → 세우기 → 삽입 (RL) | seed 42 | env 0-$((N - 1))"
  else case $g in large) I=$M9200; X+=(V2_V1FIRST=1);; *) I=$(cat experiments/hybrid_$g/best.txt);; esac
       L="$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42 | env 0-$((N - 1))"; fi
  local t0=$(date +%s)
  hpg $g $m 42 $I $D/${g}_${m}_s42.pt "${X[@]}" -- --video $D/${g}_${m}_s42.mp4 --video_allrl --video_every 2 --show $SHOW $CAM --label "$L"
  log "grid $g $m N=$N: $(( ($(date +%s) - t0) / 60 )) min, $(grep -h '^VIDEO ' $D/${g}_${m}_s42.out | cut -c1-140)"; echo $(( $(date +%s) - t0 )); }
sbs() { local g=$1 N=$2 D=$V/raw_n$2 J
  case $g in large) J=experiments/hybrid_v2/compare_v1first.json;; *) J=experiments/hybrid_$g/compare.json;; esac
  [ -f $D/${g}_rlonly_s42.mp4 ] && [ -f $D/${g}_hybrid_s42.mp4 ] || { log "grid $g: raw video missing"; return 1; }
  [ -f $V/env4/${g}_allrl_vs_hybrid.mp4 ] || cp $V/${g}_allrl_vs_hybrid.mp4 $V/env4/ 2>/dev/null
  python3 experiments/hybrid_gears/make_sbs_grid.py $D/${g}_rlonly_s42.mp4 $D/${g}_hybrid_s42.mp4 $V/${g}_allrl_vs_hybrid.mp4 \
    "전체 RL  $(rate $J all-RL)" "하이브리드 (RL + cuRobo + RL)  $(rate $J 'hybrid v2')" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-$((N - 1)))" >> $V/video.log 2>&1
  log "grid $g -> $V/${g}_allrl_vs_hybrid.mp4 ($(tail -1 $V/video.log | cut -c1-120))"; }
T=$(render large rlonly 16 | tail -1); N=16
if [ "${T:-99999}" -gt 1200 ]; then N=8; log "grid: first 16-env run took $((T / 60)) min > 20 -> N=8 for all"; render large rlonly 8 > /dev/null; else log "grid: first 16-env run $((T / 60)) min -> N=16"; fi
render large hybrid $N > /dev/null; sbs large $N
for g in medium small; do render $g rlonly $N > /dev/null; render $g hybrid $N > /dev/null; sbs $g $N; done
echo $N > $V/grid_N.txt; log "VIDEOS_GRID DONE (N=$N)"
