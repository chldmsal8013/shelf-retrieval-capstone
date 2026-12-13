#!/bin/bash
# H (user item ②, 12-03): wrist tilt compensation insertion, Place-InsertTiltComp-Large-V0 (config/ur5/tiltcomp_env_cfg.py, registered by
# experiments/day_1206/train_tiltcomp.py): model_5700 resumed on Reorient V3 hand-over states (insert_mix/record/ro_train.pt, held-out
# ro_test.pt), LR 2e-5 fixed, up to 8 h, 256 envs, action_rate -0.005. Runs after stage G (after the queue's D5 fine-tune and F).
# Not started if the 5-seed evaluation could not end before 12-06 20:00 (reported as "in progress" / 진행 중).
# Selection as D5: held-out top 4 (seed 42) -> all-RL e2e 42 / 7 / 123 -> best -> 1001 / 2002; compared with model_5700 (45.0 %) and the
# D5 fine-tune; adopted for all-RL large only if the 5-seed mean beats the adopted all-RL large result.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
O=$Q6/H; mkdir -p $O/e2e $O/train $O/smoke
T=Isaac-ShelfRetrieval-Place-InsertTiltComp-Large-V0; TV0=Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V0; RN=insert_tiltcomp_large
TR=$(pwd)/experiments/insert_mix/record/ro_train.pt; TE=$(pwd)/experiments/insert_mix/record/ro_test.pt
# reserve 3 h after training: held-out evals + 14 end-to-end runs (~2.5 min each) + margin
H=$(python3 -c "print(round(min(8.0, ($(left_min) - 180) / 60), 2))")
if ! python3 -c "import sys; sys.exit(0 if $H >= 1.5 else 1)"; then
  log "H: DEADLINE, only $H h of training would fit before the 5-seed evaluation must end; not started (진행 중)"
  python3 experiments/day_1206/report_h.py notstarted "$H" > /dev/null; log "STAGE H DONE"; exit 0; fi
log "H smoke test (16 envs, 2 iterations)"
SHELF_BRIDGE_STATES=$TR python -u experiments/day_1206/train_tiltcomp.py --task $T --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_tiltcomp \
  --resume --load_run $INSRUN --checkpoint $INSCK > $O/smoke/smoke.log 2>&1 || { log "H: smoke test failed (see $O/smoke/smoke.log), stopped"; python3 experiments/day_1206/report_h.py smokefail "$H" > /dev/null; exit 1; }
grep -q "tiltcomp_upright" $O/smoke/smoke.log && log "H smoke ok (reward terms present)" || log "H smoke: run ended, reward term names not found in the log (check $O/smoke/smoke.log)"
H=$(python3 -c "print(round(min(8.0, ($(left_min) - 180) / 60), 2))")
log "H train start (model_5700 on V3 hand-overs, TiltComp rewards, LR 2e-5, max $H h)"
SHELF_BRIDGE_STATES=$TR python -u experiments/day_1206/train_tiltcomp.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 60000 --run_name $RN \
  env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00002 \
  --resume --load_run $INSRUN --checkpoint $INSCK > $O/train/train_console.log 2>&1 &
TP=$!; sleep 1; log "train $RN pid $TP"
INS_OUT=$(pwd)/$O/train INS_TASK=$TV0 INS_TESTS="ro=$TE" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train/train_console.log $RN $H > $O/train/monitor_console.log 2>&1
RUN=$(ls -d $LOGS/*_$RN | tail -1)
C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
log "H train end ($RUN); held-out top 4 (seed 42): $C"
BEST=""; BM=-1
for k in $C; do
  for s in 42 7 123; do hpg6 large rlonly $s $RUN/model_$k.pt $O/e2e/ft${k}_s$s.pt; done
  [ -f $O/e2e/ft${k}_s123.pt ] || continue
  m=$(seated $O/e2e/ft${k}_s{42,7,123}.pt); log "H candidate model_$k all-RL e2e 42/7/123 mean $m %"
  if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
done
[ -n "$BEST" ] && echo "$RUN/model_$BEST.pt" > $O/best.txt && for s in 1001 2002; do hpg6 large rlonly $s $RUN/model_$BEST.pt $O/e2e/ft${BEST}_s$s.pt; done
if [ -n "$BEST" ] && [ -f $O/e2e/ft${BEST}_s2002.pt ]; then
  M5=$(mean5 $O/e2e/ft$BEST)
  ROWS=(--row "TiltComp model_$BEST=$O/e2e/ft$BEST" --row "model_5700 (12-03, 45.0 %)=experiments/hybrid_ft/e2e/rlonly")
  [ -f $Q6/D5/best.txt ] && DB=$(basename $(cat $Q6/D5/best.txt) .pt | sed 's/model_//') && [ -f $Q6/D5/e2e/ft${DB}_s2002.pt ] && ROWS+=(--row "D5 release-style fine-tune model_$DB=$Q6/D5/e2e/ft$DB")
  python3 experiments/hybrid_gears/compare.py --title "large all-RL: TiltComp insertion (model_$BEST) vs model_5700 vs D5" "${ROWS[@]}" --json $O/compare.json > $O/compare.md 2> $O/compare.err
  if [ -f $Q6/adopted_allrl_large.txt ]; then A0=$(cut -d' ' -f3 $Q6/adopted_allrl_large.txt); else A0=$(mean5 experiments/hybrid_ft/e2e/rlonly); fi
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$A0') else 1)"; then
    echo "$O/e2e/ft$BEST $RUN/model_$BEST.pt $M5" > $Q6/adopted_allrl_large.txt; echo allrl_large >> $Q6/changed_gears.txt; log "H ADOPTED model_$BEST: all-RL large 5 seeds $M5 % > $A0 %"
    python3 experiments/day_1206/make_final_1206b.py experiments/2026-12-06_final_comparison.md > /dev/null 2> $Q6/H_final.err; log "H: final table updated -> experiments/2026-12-06_final_comparison.md"
    # 16-env video for the changed gear, as stage_F (same camera, seed 42, env 0-15); raw all-RL file under a new name
    V=final_videos/final_1207_v2; D=$V/raw_n16; mkdir -p $D; CAM="--eye -0.45 -0.75 0.95 --lookat 0.40 0.25 0.30 --eye2 0.45 0.25 0.65 --lookat2 0.0 0.62 0.40"
    read AP APL AI AM < $Q6/adopted_large.txt; XV=(VIDEO_GRID=4); [ "$APL" = v1f ] && XV+=(V2_V1FIRST=1)
    hpg6 large rlonly 42 $RUN/model_$BEST.pt $D/large_rlonly_tiltcomp_s42.pt VIDEO_GRID=4 -- --video $D/large_rlonly_tiltcomp_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
      --label "large 전체 RL: 집기 → 세우기 → 삽입 (RL, 기울기 보정) | seed 42 | env 0-15"
    hpg6 large hybrid 42 $AI $D/large_hybrid_s42.pt "${XV[@]}" -- --video $D/large_hybrid_s42.mp4 --video_allrl --video_every 2 --show $(seq -s' ' 0 15) $CAM \
      --label "large 하이브리드: 집기 RL → 이동+세우기 cuRobo → 삽입 RL | seed 42 | env 0-15"
    RA=$(python3 -c "import json; r = json.load(open('$Q6/F/large.json'))['all-RL']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
    RH=$(python3 -c "import json; r = json.load(open('$Q6/F/large.json'))['hybrid']; print(f\"{r['mean']:.1f}% (5시드: {'/'.join(str(x) for x in r['per'])})\")")
    [ -f $D/large_rlonly_tiltcomp_s42.mp4 ] && [ -f $D/large_hybrid_s42.mp4 ] && python3 experiments/hybrid_gears/make_sbs_grid.py $D/large_rlonly_tiltcomp_s42.mp4 $D/large_hybrid_s42.mp4 \
      $V/large_allrl_vs_hybrid.mp4 "전체 RL  $RA" "하이브리드 (RL + cuRobo + RL)  $RH" "large gear: 전체 RL vs 하이브리드 (seed 42, 같은 칸 = 같은 env 0-15)" >> $V/video.log 2>&1 \
      && log "H: large video -> $V/large_allrl_vs_hybrid.mp4" || log "H: large video missing (deadline?)"
  else log "H not adopted: model_$BEST 5 seeds $M5 % <= adopted all-RL large $A0 %"; fi
  python3 experiments/day_1206/report_h.py done "$H" > /dev/null
else
  log "H: 5-seed evaluation not finished (deadline or no candidate), reported as in progress"; python3 experiments/day_1206/report_h.py partial "$H" > /dev/null
fi
log "STAGE H DONE"
