#!/bin/bash
# J (user request 12-04, conditional, after I): TiltComp progress rewards on the small HYBRID insertion (Place-InsertTiltComp-HybridSmall-V0,
# config/ur5/tiltcomp_hybrid_env_cfg.py, registered by train_tiltcomp_hybrid.py). Same gate as I: H's best candidate beats the large all-RL
# result adopted before H by >= +2.0 points on the 42 / 7 / 123 mean (I's gate.txt if I wrote one, else computed the same way).
# Start: the adopted small hybrid insertion (adopted_small.txt, E_small_b model_14750); states: v2 planner cuRobo ends
# (experiments/hybrid_small/record train / held-out test); LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate -0.005, up to 6 h; not
# started if the 5-seed evaluation could not end before 12-06 20:00 (진행 중). Selection as e_ft: held-out top 4 (seed 42) -> hybrid e2e
# 42 / 7 / 123 -> best -> 1001 / 2002; adopted only if the 5-seed mean > adopted small hybrid; then final table (make_final_1206b.py) and
# the small 16-env video (as stage_F) are updated.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
O=$Q6/J; mkdir -p $O/e2e $O/train $O/smoke; rm -f $O/gate.txt $O/status.txt
if [ -f $Q6/I/gate.txt ]; then cp $Q6/I/gate.txt $O/gate.txt
else
  HB=$(cat $Q6/H/best.txt 2>/dev/null); HK=$(basename "$HB" .pt | sed 's/model_//')
  B0=experiments/hybrid_ft/e2e/rlonly; BL="model_5700"
  if [ -f $Q6/D5/best.txt ]; then DK=$(basename $(cat $Q6/D5/best.txt) .pt | sed 's/model_//')
    if [ -f $Q6/D5/e2e/ft${DK}_s2002.pt ] && python3 -c "import sys; sys.exit(0 if float('$(mean5 $Q6/D5/e2e/ft$DK)') > float('$(mean5 $B0)') else 1)"; then B0=$Q6/D5/e2e/ft$DK; BL="D5 model_$DK"; fi; fi
  B3=$(seated ${B0}_s{42,7,123}.pt)
  if [ -n "$HK" ] && [ -f $Q6/H/e2e/ft${HK}_s123.pt ]; then
    H3=$(seated $Q6/H/e2e/ft${HK}_s{42,7,123}.pt)
    if python3 -c "import sys; sys.exit(0 if float('$H3') - float('$B3') >= 2.0 else 1)"; then
      echo "run: H model_$HK 42/7/123 $H3 % vs large all-RL before H ($BL) $B3 % (>= +2.0)" > $O/gate.txt
    else echo "skip: H model_$HK 42/7/123 $H3 % vs large all-RL before H ($BL) $B3 %: gain below +2.0 points" > $O/gate.txt; fi
  else echo "skip: H has no 42/7/123 result (H not run, not finished or stopped; see experiments/day_1206/queue.log)" > $O/gate.txt; fi
fi
log "J gate: $(cat $O/gate.txt)"
if ! grep -q "^run" $O/gate.txt; then python3 experiments/day_1206/report_j.py > /dev/null; log "STAGE J DONE (skipped)"; exit 0; fi

g=small; read AP APL AI AM < $Q6/adopted_$g.txt; XV=(); [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
LR_=$(basename $(dirname $AI)); CK=$(basename $AI); SD=experiments/hybrid_small/record
T=Isaac-ShelfRetrieval-Place-InsertTiltComp-HybridSmall-V0; TV0=Isaac-ShelfRetrieval-Place-InsertFromHybrid-Small-V0; RN=insert_tiltcomp_hybrid_small
echo "$AI $AM" > $O/start.txt
H=$(python3 -c "print(round(min(6.0, ($(left_min) - 180) / 60), 2))")
if ! python3 -c "import sys; sys.exit(0 if $H >= 1.5 else 1)"; then
  echo "진행 중 (not started: only $H h of training would fit before the 5-seed evaluation must end)" > $O/status.txt; log "J: DEADLINE, not started (진행 중)"
  python3 experiments/day_1206/report_j.py > /dev/null; log "STAGE J DONE"; exit 0; fi
log "J smoke test (16 envs, 2 iterations)"
SHELF_BRIDGE_STATES=$(pwd)/$SD/train.pt python -u experiments/day_1206/train_tiltcomp_hybrid.py --task $T --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_tiltcomp_hybrid_small \
  --resume --load_run $LR_ --checkpoint $CK > $O/smoke/smoke.log 2>&1 || { echo "stopped: smoke test failed ($O/smoke/smoke.log)" > $O/status.txt; log "J: smoke test failed, stopped"; python3 experiments/day_1206/report_j.py > /dev/null; exit 1; }
H=$(python3 -c "print(round(min(6.0, ($(left_min) - 180) / 60), 2))")
log "J train start (from $LR_/$CK on $SD, TiltComp rewards, LR 2e-5, max $H h)"
SHELF_BRIDGE_STATES=$(pwd)/$SD/train.pt python -u experiments/day_1206/train_tiltcomp_hybrid.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 80000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $LR_ --checkpoint $CK > $O/train/train_console.log 2>&1 &
TP=$!; sleep 1; log "train $RN pid $TP"
INS_OUT=$(pwd)/$O/train INS_TASK=$TV0 INS_TESTS="ro=$(pwd)/$SD/test.pt" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train/train_console.log $RN $H > $O/train/monitor_console.log 2>&1
RUN=$(ls -d $LOGS/*_$RN | tail -1)
C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
log "J train end ($RUN); held-out top 4 (seed 42): $C"
BEST=""; BM=-1
for k in $C; do
  for s in 42 7 123; do hpg6 $g hybrid $s $RUN/model_$k.pt $O/e2e/ft${k}_s$s.pt "${XV[@]}"; done
  [ -f $O/e2e/ft${k}_s123.pt ] || continue
  m=$(seated $O/e2e/ft${k}_s{42,7,123}.pt); log "J candidate model_$k hybrid e2e 42/7/123 mean $m %"
  if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
done
[ -n "$BEST" ] && echo "$RUN/model_$BEST.pt" > $O/best.txt && for s in 1001 2002; do hpg6 $g hybrid $s $RUN/model_$BEST.pt $O/e2e/ft${BEST}_s$s.pt "${XV[@]}"; done
if [ -z "$BEST" ] || [ ! -f $O/e2e/ft${BEST}_s2002.pt ]; then
  echo "진행 중 (5-seed evaluation not finished before the deadline)" > $O/status.txt; log "J: 5-seed evaluation not finished (진행 중)"
  python3 experiments/day_1206/report_j.py > /dev/null; log "STAGE J DONE"; exit 0; fi
M5=$(mean5 $O/e2e/ft$BEST)
python3 experiments/hybrid_gears/compare.py --title "small hybrid: TiltComp insertion (model_$BEST) vs adopted ($(basename $AI)) vs all-RL" \
  --row "TiltComp model_$BEST=$O/e2e/ft$BEST" --row "adopted before ($(basename $AI))=$AP" --row "all-RL=$(allrl_of $g)" --json $O/compare.json > $O/compare.md 2> $O/compare.err
if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$AM') else 1)"; then
  echo "$O/e2e/ft$BEST $APL $RUN/model_$BEST.pt $M5" > $Q6/adopted_$g.txt; echo $g >> $Q6/changed_gears.txt
  echo "adopted: model_$BEST 5 seeds $M5 % > adopted $AM %" > $O/status.txt; log "J ADOPTED model_$BEST: small hybrid 5 seeds $M5 % > $AM %"
  python3 experiments/day_1206/make_final_1206b.py experiments/2026-12-06_final_comparison.md > /dev/null 2> $Q6/J_final.err; log "J: final table updated -> experiments/2026-12-06_final_comparison.md"
  V=final_videos/final_1207_v2; D=$V/raw_n16; mkdir -p $D; CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
  IR=$(ins_allrl_of $g); RR=$D/${g}_rlonly_s42; [ -f $Q6/adopted_allrl_$g.txt ] && IR=$(cut -d' ' -f2 $Q6/adopted_allrl_$g.txt) && RR=$D/${g}_rlonly_tiltcomp_s42
  hpg6 $g rlonly 42 $IR $RR.pt VIDEO_GRID=4 -- --video $RR.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
    --label "$g 전체 RL: 집기 → 세우기 → 삽입 (RL) | seed 42 | env 0-15"
  hpg6 $g hybrid 42 $RUN/model_$BEST.pt $D/${g}_hybrid_tiltcomp_s42.pt VIDEO_GRID=4 "${XV[@]}" -- --video $D/${g}_hybrid_tiltcomp_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
    --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL (기울기 보정) | seed 42 | env 0-15"
  RA=$(python3 -c "import json; r = json.load(open('$Q6/F/$g.json'))['all-RL']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
  RH=$(python3 -c "import json; r = json.load(open('$Q6/F/$g.json'))['hybrid']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
  [ -f $RR.mp4 ] && [ -f $D/${g}_hybrid_tiltcomp_s42.mp4 ] && python3 experiments/hybrid_gears/make_sbs_grid.py $RR.mp4 $D/${g}_hybrid_tiltcomp_s42.mp4 \
    $V/${g}_allrl_vs_hybrid.mp4 "전체 RL  $RA" "하이브리드 (RL + cuRobo + RL)  $RH" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-15)" >> $V/video.log 2>&1 \
    && log "J: small video -> $V/${g}_allrl_vs_hybrid.mp4" || log "J: small video missing (deadline?)"
else echo "not adopted: model_$BEST 5 seeds $M5 % <= adopted $AM %" > $O/status.txt; log "J not adopted: model_$BEST 5 seeds $M5 % <= $AM %"; fi
python3 experiments/day_1206/report_j.py > /dev/null
log "STAGE J DONE"
