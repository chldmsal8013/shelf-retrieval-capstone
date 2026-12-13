#!/bin/bash
# 12-03 (user request): presentation "success example" per gear: one env where all-RL and cuRobo + RL both seat, side by side.
# Same settings as the 16-env videos (seed 42, 256 envs, same checkpoints, large hybrid V2_V1FIRST=1); only the chosen env is
# rendered, closer camera, native 1280x720 tile (pipe_reorient VIDEO_GRID=1 VIDEO_FULL=1). Env rule fixed in advance: the first
# candidate (user's list order) that seats in BOTH reruns; a failed candidate is logged and the next one rendered.
# Candidates: large 3 7 | medium 1 10 11 | small 0. Output final_videos/final_1207/success_pair/<gear>_success_pair.mp4.
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
V=final_videos/final_1207/success_pair; RAW=$V/raw; mkdir -p $RAW
# closer than the 16-env camera: carry view eye 15 % toward the look-at point; axle close-up eye 25 % closer and look-at lowered to
# z 0.36 (axle base mid-frame). Checked on a large all-RL env 3 test render (success_pair/cam_test/t2_*).
CAM="--eye -0.3225 -0.60 0.8525 --lookat 0.40 0.25 0.30 --eye2 0.3375 0.3425 0.5775 --lookat2 0.0 0.62 0.36"
seated_at() { python3 -c "import torch,sys; print(int(bool(torch.load(sys.argv[1], weights_only=False)['seated'][int(sys.argv[2])])))" "$1" "$2"; }
render1() { local g=$1 m=$2 e=$3 I L X=(VIDEO_GRID=1 VIDEO_FULL=1)
  if [ $m = rlonly ]; then I=$(ins_allrl_of $g); L="$g gear  전체 RL | seed 42 | env $e"
  else case $g in large) I=$M9200; X+=(V2_V1FIRST=1);; *) I=$(cat experiments/hybrid_$g/best.txt);; esac; L="$g gear  cuRobo + RL | seed 42 | env $e"; fi
  local t0=$(date +%s)
  hpg $g $m 42 $I $RAW/${g}_${m}_e$e.pt "${X[@]}" -- --video $RAW/${g}_${m}_e$e.mp4 --video_allrl --video_every 2 --show $e $CAM --label "$L"
  log "pair $g $m env $e: $(( ($(date +%s) - t0) / 60 )) min, seated $(seated_at $RAW/${g}_${m}_e$e.pt $e)"; }
pair() { local g=$1; shift; local e
  for e in "$@"; do
    render1 $g rlonly $e; if [ "$(seated_at $RAW/${g}_rlonly_e$e.pt $e)" != 1 ]; then log "pair $g: env $e all-RL failed in the rerun -> next candidate"; continue; fi
    render1 $g hybrid $e; if [ "$(seated_at $RAW/${g}_hybrid_e$e.pt $e)" != 1 ]; then log "pair $g: env $e hybrid failed in the rerun -> next candidate"; continue; fi
    python3 experiments/hybrid_gears/make_success_pair.py $e $V/${g}_success_pair.mp4 "성공 예시 (seed 42, env $e)" \
      $RAW/${g}_rlonly_e$e.mp4 $RAW/${g}_rlonly_e${e}_hyb.pt "전체 RL" $RAW/${g}_hybrid_e$e.mp4 $RAW/${g}_hybrid_e${e}_hyb.pt "cuRobo + RL" >> $V/pair.log 2>&1
    echo "$g $e" >> $V/chosen.txt; log "pair $g -> env $e: $(tail -1 $V/pair.log | cut -c1-200)"; return 0
  done
  log "pair $g: no candidate seated in both reruns"; return 1; }
log "SUCCESS_PAIR start"
rm -f $V/chosen.txt
pair large 3 7; pair medium 1 10 11; pair small 0
log "SUCCESS_PAIR DONE"
