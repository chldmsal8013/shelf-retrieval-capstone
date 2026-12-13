#!/bin/bash
# COPY of stage_I.sh (12-05, after the reboot): medium only; small is not run (시간 부족으로 미실행, user decision).
# I (user request 12-03, conditional, after H): TiltComp progress rewards on the medium / small all-RL insertion
# (Place-InsertTiltComp-Medium-V0 / -Small-V0, config/ur5/tiltcomp_gears_env_cfg.py, registered by train_tiltcomp_gears.py).
# Runs only if H's best candidate beats the large all-RL result adopted before H by >= +2.0 points on the 42 / 7 / 123 mean
# (before H = the D5 fine-tune if D5 was adopted, else model_5700 = experiments/hybrid_ft/e2e/rlonly). Otherwise skipped, reason in the report.
# Per gear (medium first, then small): resume the gear's current all-RL insertion (medium model_8800, small model_9000) on its Reorient
# hand-over states (experiments/gear_<g>/record/switch_train.pt, held-out switch_test.pt), LR 2e-5 fixed, entropy 0.001, 256 envs,
# action_rate -0.005, up to 8 h; not started if the 5-seed evaluation could not end before 12-06 20:00 (진행 중). Selection: held-out top 4
# (seed 42) -> all-RL e2e 42 / 7 / 123 -> best -> 1001 / 2002; adopted only if the 5-seed mean beats the gear's current all-RL value;
# then the 12-06 final table (make_final_1206b.py) and the gear's 16-env video (as stage_F) are updated.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
O=$Q6/I; mkdir -p $O; rm -f $O/status_*.txt $O/gate.txt
# ---- gate ----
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
log "I gate: $(cat $O/gate.txt)"
if ! grep -q "^run" $O/gate.txt; then python3 experiments/day_1206/report_i.py > /dev/null; log "STAGE I DONE (skipped)"; exit 0; fi

tc_gear() { local g=$1 G=$2 D=$O/$1; mkdir -p $D/e2e $D/train $D/smoke
  local INS0=$(ins_allrl_of $g); local LR_=$(basename $(dirname $INS0)) CK=$(basename $INS0)
  local T=Isaac-ShelfRetrieval-Place-InsertTiltComp-$G-V0 TV0=Isaac-ShelfRetrieval-Place-InsertFromBridge-$G-V0 RN=insert_tiltcomp_$g
  local TR=$(pwd)/experiments/gear_$g/record/switch_train.pt TE=$(pwd)/experiments/gear_$g/record/switch_test.pt
  local H=$(python3 -c "print(round(min(8.0, ($(left_min) - 180) / 60), 2))")
  if ! python3 -c "import sys; sys.exit(0 if $H >= 1.5 else 1)"; then
    echo "진행 중 (not started: only $H h of training would fit before the 5-seed evaluation must end)" > $O/status_$g.txt; log "I $g: DEADLINE, not started (진행 중)"; return 1; fi
  log "I $g smoke test (16 envs, 2 iterations)"
  SHELF_BRIDGE_STATES=$TR python -u experiments/day_1206/train_tiltcomp_gears.py --task $T --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_tiltcomp_$g \
    --resume --load_run $LR_ --checkpoint $CK > $D/smoke/smoke.log 2>&1 || { echo "stopped: smoke test failed ($D/smoke/smoke.log)" > $O/status_$g.txt; log "I $g: smoke test failed, stopped"; return 1; }
  H=$(python3 -c "print(round(min(8.0, ($(left_min) - 180) / 60), 2))")
  log "I $g train start (from $LR_/$CK on switch_train, TiltComp rewards, LR 2e-5, max $H h)"
  SHELF_BRIDGE_STATES=$TR python -u experiments/day_1206/train_tiltcomp_gears.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 60000 --run_name $RN \
    env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
    --resume --load_run $LR_ --checkpoint $CK > $D/train/train_console.log 2>&1 &
  local TP=$!; sleep 1; log "train $RN pid $TP"
  INS_OUT=$(pwd)/$D/train INS_TASK=$TV0 INS_TESTS="ro=$TE" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $D/train/train_console.log $RN $H > $D/train/monitor_console.log 2>&1
  local RUN=$(ls -d $LOGS/*_$RN | tail -1)
  local C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$D/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
  log "I $g train end ($RUN); held-out top 4 (seed 42): $C"
  local BEST="" BM=-1 k s m
  for k in $C; do
    for s in 42 7 123; do hpg6 $g rlonly $s $RUN/model_$k.pt $D/e2e/ft${k}_s$s.pt; done
    [ -f $D/e2e/ft${k}_s123.pt ] || continue
    m=$(seated $D/e2e/ft${k}_s{42,7,123}.pt); log "I $g candidate model_$k all-RL e2e 42/7/123 mean $m %"
    if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
  done
  [ -n "$BEST" ] && echo "$RUN/model_$BEST.pt" > $D/best.txt && for s in 1001 2002; do hpg6 $g rlonly $s $RUN/model_$BEST.pt $D/e2e/ft${BEST}_s$s.pt; done
  if [ -z "$BEST" ] || [ ! -f $D/e2e/ft${BEST}_s2002.pt ]; then echo "진행 중 (5-seed evaluation not finished before the deadline)" > $O/status_$g.txt; log "I $g: 5-seed evaluation not finished (진행 중)"; return 1; fi
  local M5=$(mean5 $D/e2e/ft$BEST) AP0=$(allrl_of $g); [ -f $Q6/adopted_allrl_$g.txt ] && AP0=$(cut -d' ' -f1 $Q6/adopted_allrl_$g.txt)
  local A0=$(mean5 $AP0)
  python3 experiments/hybrid_gears/compare.py --title "$g all-RL: TiltComp insertion (model_$BEST) vs current ($(basename $INS0))" \
    --row "TiltComp model_$BEST=$D/e2e/ft$BEST" --row "current all-RL=$AP0" --json $D/compare.json > $D/compare.md 2> $D/compare.err
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
    echo "$D/e2e/ft$BEST $RUN/model_$BEST.pt $M5" > $Q6/adopted_allrl_$g.txt; echo allrl_$g >> $Q6/changed_gears.txt
    echo "adopted: model_$BEST 5 seeds $M5 % > current $A0 %" > $O/status_$g.txt; log "I $g ADOPTED model_$BEST: all-RL 5 seeds $M5 % > $A0 %"
    python3 experiments/day_1206/make_final_1206b.py experiments/2026-12-06_final_comparison.md > /dev/null 2> $Q6/I_final.err; log "I: final table updated -> experiments/2026-12-06_final_comparison.md"
    local V=final_videos/final_1207_v2; local DV=$V/raw_n16; mkdir -p $DV
    local CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40" AP APL AI AM XV=(VIDEO_GRID=4)
    read AP APL AI AM < $Q6/adopted_$g.txt; [ "$APL" = v1f ] && XV+=(V2_V1FIRST=1)
    hpg6 $g rlonly 42 $RUN/model_$BEST.pt $DV/${g}_rlonly_tiltcomp_s42.pt VIDEO_GRID=4 -- --video $DV/${g}_rlonly_tiltcomp_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
      --label "$g 전체 RL: 집기 → 세우기 → 삽입 (RL, 기울기 보정) | seed 42 | env 0-15"
    hpg6 $g hybrid 42 $AI $DV/${g}_hybrid_s42.pt "${XV[@]}" -- --video $DV/${g}_hybrid_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
      --label "$g 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42 | env 0-15"
    local RA=$(python3 -c "import json; r = json.load(open('$Q6/F/$g.json'))['all-RL']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
    local RH=$(python3 -c "import json; r = json.load(open('$Q6/F/$g.json'))['hybrid']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
    [ -f $DV/${g}_rlonly_tiltcomp_s42.mp4 ] && [ -f $DV/${g}_hybrid_s42.mp4 ] && python3 experiments/hybrid_gears/make_sbs_grid.py $DV/${g}_rlonly_tiltcomp_s42.mp4 $DV/${g}_hybrid_s42.mp4 \
      $V/${g}_allrl_vs_hybrid.mp4 "전체 RL  $RA" "하이브리드 (RL + cuRobo + RL)  $RH" "$g gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-15)" >> $V/video.log 2>&1 \
      && log "I $g video -> $V/${g}_allrl_vs_hybrid.mp4" || log "I $g: video missing (deadline?)"
  else echo "not adopted: model_$BEST 5 seeds $M5 % <= current $A0 %" > $O/status_$g.txt; log "I $g not adopted: model_$BEST 5 seeds $M5 % <= $A0 %"; fi; }

tc_gear medium Medium
echo "시간 부족으로 미실행 (12-05 재부팅 후 일정 재조정: I는 medium만, 사용자 결정)" > $O/status_small.txt; log "I small: 시간 부족으로 미실행 (user decision 12-05)"
python3 experiments/day_1206/report_i.py > /dev/null
log "STAGE I DONE"
