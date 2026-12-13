#!/bin/bash
# 12-07 queue stage (user request 12-06): TiltComp progress rewards (gear tilt + axle xy distance, as H) on one insertion policy.
# usage: stage_tc.sh <tag> <gear> <Gear> <hybrid|rlonly> <max h>
#   hybrid: start = adopted hybrid insertion (experiments/day_1207/adopted_<g>.txt), env Place-InsertTiltComp-Hybrid<G>-V0, states = the adopted
#           planner's cuRobo end states (large: day_1206/E_large/record (v1-first), medium / small: hybrid_<g>/record (v2)); eval: hybrid e2e.
#   rlonly: start = current all-RL insertion, env Place-InsertTiltComp-<G>-V0, states = Reorient hand-overs gear_<g>/record/switch_*.pt; eval: all-RL e2e.
# LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate -0.005; training hours = min(max, until 12-07 11:30, deadline - 100 min); not started
# ("미실행") if < 1 h fits. Selection: held-out top 4 (seed 42) -> e2e 42 / 7 / 123 -> best -> 1001 / 2002; adopted only if the 5-seed mean
# beats the current one (12-06 fix: the run's first checkpoint = the start model after one update is not a candidate); then experiments/2026-12-07_final_comparison.md and (if it fits) the gear's 16-env video in final_videos/final_1207_v3.
source ~/shelf_retrieval/experiments/day_1207/lib8.sh
tag=$1; g=$2; G=$3; M=$4; MAXH=$5; O=$Q7/$tag; mkdir -p $O/e2e $O/train $O/smoke; rm -f $O/status.txt
if [ $tag = J_small ]; then  # user 12-07 night: J-small is not run
  echo "생략: 하이브리드에는 기울기 보정 효과 없음으로 생략 (사용자 결정 12-07; J-medium: $(head -c 80 $Q7/J_medium/status.txt 2>/dev/null))" > $O/status.txt; log "$tag: 생략 (user decision 12-07)"
  echo "$M - - -" > $O/start.txt; python3 experiments/day_1207/report_tc.py $tag $g $M > /dev/null 2> $O/report.err; exit 0; fi
XV=()
if [ $M = hybrid ]; then
  read AP0 APL INS0 A0 < $Q7/adopted_$g.txt; [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
  T=Isaac-ShelfRetrieval-Place-InsertTiltComp-Hybrid$G-V0; TV0=Isaac-ShelfRetrieval-Place-InsertFromHybrid-$G-V0; PY=experiments/day_1207/train_tiltcomp_hybrid2.py
  case $g in large) SD=$Q6/E_large/record;; *) SD=experiments/hybrid_$g/record;; esac; TR=$(pwd)/$SD/train.pt; TE=$(pwd)/$SD/test.pt
else
  AP0=$(cur_allrl $g); INS0=$(cur_allrl_ins $g); A0=$(mean5 $AP0); APL=-
  T=Isaac-ShelfRetrieval-Place-InsertTiltComp-$G-V0; TV0=Isaac-ShelfRetrieval-Place-InsertFromBridge-$G-V0; PY=experiments/day_1206/train_tiltcomp_gears.py
  TR=$(pwd)/experiments/gear_$g/record/switch_train.pt; TE=$(pwd)/experiments/gear_$g/record/switch_test.pt
fi
LR_=$(basename $(dirname $INS0)); CK=$(basename $INS0); RN=insert_tc7_$tag; K0=$(basename $CK .pt | sed "s/model_//")
[ $tag = I_small ] && bash experiments/day_1207/fix_start.sh J_medium medium hybrid  # user 12-06: J_medium fix-up before the next stage
echo "$M $INS0 $AP0 $A0 $APL" > $O/start.txt
rep() { python3 experiments/day_1207/report_tc.py $tag $g $M > /dev/null 2> $O/report.err; }
H=$(train_hours $MAXH)
if ! python3 -c "import sys; sys.exit(0 if $H >= 1.0 else 1)"; then
  echo "미실행 (only $H h of training would fit before 11:30 / the 13:00 5-seed deadline)" > $O/status.txt; log "$tag: DEADLINE, not started (미실행)"; rep; exit 0; fi
log "$tag smoke test (16 envs, 2 iterations)"
SHELF_BRIDGE_STATES=$TR python -u $PY --task $T --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_tc7_$tag \
  --resume --load_run $LR_ --checkpoint $CK > $O/smoke/smoke.log 2>&1 || { echo "stopped: smoke test failed ($O/smoke/smoke.log)" > $O/status.txt; log "$tag: smoke test failed, stopped"; rep; exit 1; }
grep -q tiltcomp $O/smoke/smoke.log || { echo "stopped: TiltComp reward terms missing in the smoke test" > $O/status.txt; log "$tag: TiltComp terms missing, stopped"; rep; exit 1; }
H=$(train_hours $MAXH)
log "$tag train start (from $LR_/$CK, $M, states ${TR#$(pwd)/}, TiltComp rewards, LR 2e-5, max $H h)"
SHELF_BRIDGE_STATES=$TR python -u $PY --task $T --num_envs 256 --seed 42 --headless --max_iterations 80000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $LR_ --checkpoint $CK > $O/train/train_console.log 2>&1 &
TP=$!; sleep 1; log "train $RN pid $TP"
INS_OUT=$(pwd)/$O/train INS_TASK=$TV0 INS_TESTS="ro=$TE" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train/train_console.log $RN $H > $O/train/monitor_console.log 2>&1
wait $TP 2>/dev/null
RUN=$(ls -d $LOGS/*_$RN | tail -1); echo $RUN > $O/run.txt
C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/train/evals/ev_ro_*_s42.json")}
r.pop($K0, None)  # start checkpoint excluded
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
log "$tag train end ($RUN); held-out top 4 (seed 42, start checkpoint model_$K0 excluded): $C"
BEST=""; BM=-1
for k in $C; do
  for s in 42 7 123; do hpg6 $g $M $s $RUN/model_$k.pt $O/e2e/ft${k}_s$s.pt "${XV[@]}"; done
  [ -f $O/e2e/ft${k}_s123.pt ] || continue
  m=$(seated $O/e2e/ft${k}_s{42,7,123}.pt); log "$tag candidate model_$k $M e2e 42/7/123 mean $m %"
  if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
done
[ -n "$BEST" ] && echo "$RUN/model_$BEST.pt" > $O/best.txt && for s in 1001 2002; do hpg6 $g $M $s $RUN/model_$BEST.pt $O/e2e/ft${BEST}_s$s.pt "${XV[@]}"; done
if [ -z "$BEST" ] || [ ! -f $O/e2e/ft${BEST}_s2002.pt ]; then
  echo "미실행 (5-seed evaluation not finished before the 13:00 deadline)" > $O/status.txt; log "$tag: 5-seed evaluation not finished (미실행)"; rep; exit 0; fi
M5=$(mean5 $O/e2e/ft$BEST)
python3 experiments/hybrid_gears/compare.py --title "$g $M: TiltComp insertion (model_$BEST) vs current ($(basename $INS0))" \
  --row "TiltComp model_$BEST=$O/e2e/ft$BEST" --row "current ($(basename $INS0))=$AP0" --json $O/compare.json > $O/compare.md 2> $O/compare.err
if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
  if [ $M = hybrid ]; then echo "$O/e2e/ft$BEST $APL $RUN/model_$BEST.pt $M5" > $Q7/adopted_$g.txt; else echo "$O/e2e/ft$BEST $RUN/model_$BEST.pt $M5" > $Q7/adopted_allrl_$g.txt; fi
  echo "adopted: model_$BEST 5 seeds $M5 % > current $A0 %" > $O/status.txt; log "$tag ADOPTED model_$BEST: $g $M 5 seeds $M5 % > $A0 %"
  python3 experiments/day_1207/make_final_1207.py experiments/2026-12-07_final_comparison.md > /dev/null 2> $O/final.err; log "$tag: final table -> experiments/2026-12-07_final_comparison.md"
  # 16-env video of the adopted gear (only if it fits before the deadline: hpg6 refuses runs within 50 min of it)
  V=final_videos/final_1207_v3; D=$V/raw_n16; mkdir -p $D; CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
  read HP HPL HI HM < $Q7/adopted_$g.txt; HX=(VIDEO_GRID=4); [ "$HPL" = v1f ] && HX+=(V2_V1FIRST=1); RI=$(cur_allrl_ins $g)
  hpg6 $g rlonly 42 $RI $D/${g}_rlonly_s42.pt VIDEO_GRID=4 -- --video $D/${g}_rlonly_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
    --label "$g 전체 RL: 집기 → 세우기 → 삽입 (RL) | seed 42 | env 0-15"
  hpg6 $g hybrid 42 $HI $D/${g}_hybrid_s42.pt "${HX[@]}" -- --video $D/${g}_hybrid_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
    --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42 | env 0-15"
  RA=$(python3 -c "import json; r = json.load(open('$Q7/F/$g.json'))['all-RL']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
  RH=$(python3 -c "import json; r = json.load(open('$Q7/F/$g.json'))['hybrid']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
  [ -f $D/${g}_rlonly_s42.mp4 ] && [ -f $D/${g}_hybrid_s42.mp4 ] && python3 experiments/hybrid_gears/make_sbs_grid.py $D/${g}_rlonly_s42.mp4 $D/${g}_hybrid_s42.mp4 \
    $V/${g}_allrl_vs_hybrid.mp4 "전체 RL  $RA" "하이브리드 (RL + cuRobo + RL)  $RH" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-15)" >> $V/video.log 2>&1 \
    && log "$tag: video -> $V/${g}_allrl_vs_hybrid.mp4" || log "$tag: video not made (deadline or error)"
else echo "not adopted: model_$BEST 5 seeds $M5 % <= current $A0 %" > $O/status.txt; log "$tag not adopted: model_$BEST 5 seeds $M5 % <= $A0 %"; fi
rep; log "STAGE $tag DONE"
