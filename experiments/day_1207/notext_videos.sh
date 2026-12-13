#!/bin/bash
# 12-07 (user): the PPT videos without text. Same renders as the originals (success pairs: experiments/day_1203/success_pair.sh,
# same envs large 3 / medium 1 / small 0, same 12-03 models and camera; three gears: stage_K42.sh's video run, seed 42 env 14, same
# 12-05 models), with NOTEXT=1 (notext/sitecustomize.py: PIL text drawing off). The empty header bar is cropped away.
# Output: final_videos/final_1207/presentation_media_notext/ (same names as presentation_media/) + raw runs under notext/.
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval
export PYTHONPATH=$PWD/experiments/day_1207/notext:$PYTHONPATH NOTEXT=1
FF=$(ls ~/.venv/isaac/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux* | head -1)
NT=experiments/day_1207/notext; V=final_videos/final_1207; PM=$V/presentation_media_notext; mkdir -p $NT/raw $NT/three $PM
crop() { $FF -loglevel error -y -i $1 -vf "crop=iw:ih-$3:0:$3" -c:v libx264 -crf 18 -pix_fmt yuv420p -an $2; }
( source experiments/day_1203/lib3.sh; LOGF=$NT/notext.log
  CAM="--eye -0.3225 -0.60 0.8525 --lookat 0.40 0.25 0.30 --eye2 0.3375 0.3425 0.5775 --lookat2 0.0 0.62 0.36"
  sa() { python3 -c "import torch,sys; print(int(bool(torch.load(sys.argv[1], weights_only=False)['seated'][int(sys.argv[2])])))" "$1" "$2"; }
  k=3; for ge in large:3 medium:1 small:0; do g=${ge%:*}; e=${ge#*:}
    for m in rlonly hybrid; do X=(VIDEO_GRID=1 VIDEO_FULL=1)
      if [ $m = rlonly ]; then I=$(ins_allrl_of $g); else case $g in large) I=$M9200; X+=(V2_V1FIRST=1);; *) I=$(cat experiments/hybrid_$g/best.txt);; esac; fi
      hpg $g $m 42 $I $NT/raw/${g}_${m}_e$e.pt "${X[@]}" -- --video $NT/raw/${g}_${m}_e$e.mp4 --video_allrl --video_every 2 --show $e $CAM --label x
      echo "[$(date '+%H:%M')] $g $m env $e seated $(sa $NT/raw/${g}_${m}_e$e.pt $e)" | tee -a $LOGF; done
    python3 experiments/hybrid_gears/make_success_pair.py $e $NT/${g}_pair_hdr.mp4 x $NT/raw/${g}_rlonly_e$e.mp4 $NT/raw/${g}_rlonly_e${e}_hyb.pt x \
      $NT/raw/${g}_hybrid_e$e.mp4 $NT/raw/${g}_hybrid_e${e}_hyb.pt x >> $LOGF 2>&1 && crop $NT/${g}_pair_hdr.mp4 $PM/0${k}_${g}_success_pair.mp4 232 \
      && echo "[$(date '+%H:%M')] -> $PM/0${k}_${g}_success_pair.mp4" | tee -a $LOGF
    k=$((k + 1)); done )
( source experiments/day_1206/lib7.sh; DL=$(date -d "2026-12-08 12:00" +%s); LOGF=$NT/notext.log; Q6=experiments/day_1206
  eval "$(sed -n '/^seq3() {/,/^  done; }/p' experiments/day_1206/stage_K42.sh)"; VENV=14
  if VIDEO_GRID=1 VIDEO_FULL=1 seq3 42 256 $NT/three _video; then
    python3 experiments/three_gears/make_three_video.py 14 $NT/three_hdr.mp4 x $NT/three 42 >> $LOGF 2>&1 && crop $NT/three_hdr.mp4 $PM/09_three_gears_s42_env14.mp4 150 \
      && echo "[$(date '+%H:%M')] three gears rerun $(python3 -c "import torch; S = torch.load('$NT/three/small_s42_video.state.pt', weights_only=False); print(sum(int(S['final_seated'][g][14]) for g in S['final_seated']))")/3 -> $PM/09_three_gears_s42_env14.mp4" | tee -a $LOGF
  else echo "three gears run failed" | tee -a $LOGF; fi )
echo "[$(date '+%H:%M')] NOTEXT DONE" | tee -a $NT/notext.log
