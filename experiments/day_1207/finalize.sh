#!/bin/bash
# 12-07 wrap-up (user request 12-06), once (lock): after S-grasp (queue_1207c.sh). First finishes the S-grasp evaluation (stage_S2.sh, no time limit); fallback at 17:00 (finalize_timer.sh, SKIP_S2=1) if it has not started by then.
# 12-07 final table (+ stage results) -> data_v3.json -> presentation_1207_v3.pptx (build_v3.js; v2 unchanged) -> validate -> preview_v3/ -> v3_changes.md
source ~/.venv/isaac/bin/activate; cd ~/shelf_retrieval; source experiments/day_1207/lib8.sh
mkdir $Q7/finalize.lock 2>/dev/null || { log "FINALIZE ($1): already done or running"; exit 0; }
log "FINALIZE start ($1)"; B=final_videos/final_1207/ppt_1207_build; FL=$Q7/finalize.log
# user 12-07 11:00: finish the S-grasp evaluation first, without the 15:30 limit
[ -z "$SKIP_S2" ] && { bash experiments/day_1207/stage_S2.sh > $Q7/stage_S2.console 2>&1; log "FINALIZE: S_grasp2 exit $?"; }
FF=$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2>> $FL
if [ -s $Q7/R3/video.txt ] && [ -f "$(cat $Q7/R3/video.txt)" ]; then $FF -y -loglevel error -sseof -1 -i $(cat $Q7/R3/video.txt) -frames:v 1 -vf scale=1280:-2 $B/img/three_allrl.jpg >> $FL 2>&1; fi
for g in large medium small; do f=final_videos/final_1207_v3/${g}_allrl_vs_hybrid.mp4; [ -f $f ] && $FF -y -loglevel error -ss 6 -i $f -frames:v 1 -vf scale=1800:-2 $B/img/${g}_n16_v3.jpg >> $FL 2>&1; done
python3 $B/make_data_v3.py $(pwd)/$B/data_v3.json >> $FL 2>&1
python3 experiments/day_1207/final_notes_1207.py $(pwd)/$B/data_v3.json >> $FL 2>&1
log "FINALIZE: experiments/2026-12-07_final_comparison.md"
S=/home/choi/.claude/skills/synced/01d23c00-4681-4646-9485-3c3c78509fe1_9ebeab7e-3e20-4441-b68b-8fde746dec18/pptx/scripts
(cd $B && NODE_PATH=$PWD/node_modules node build_v3.js) >> $FL 2>&1 || { log "FINALIZE: build_v3.js FAILED (see $FL)"; exit 1; }
$B/pyenv/bin/python $S/office/validate.py final_videos/final_1207/presentation_1207_v3.pptx >> $FL 2>&1 && V=passed || V=FAILED
rm -rf $B/preview_v3; mkdir -p $B/preview_v3
(cd $B/preview_v3 && ../pyenv/bin/python $S/office/soffice.py --headless --convert-to pdf --outdir . ../../presentation_1207_v3.pptx > /dev/null 2>&1; pdftoppm -png -r 110 presentation_1207_v3.pdf slide && rm presentation_1207_v3.pdf)
$B/pyenv/bin/python $B/v3_changes.py >> $FL 2>&1
log "FINALIZE done ($1): presentation_1207_v3.pptx ($(du -h final_videos/final_1207/presentation_1207_v3.pptx | cut -f1), validation $V), $(ls $B/preview_v3 | wc -l) previews, changes $B/v3_changes.md"
