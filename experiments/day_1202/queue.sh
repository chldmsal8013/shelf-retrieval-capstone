#!/bin/bash
# 12-02 day / night GPU queue (user order, one sim at a time, each training max 4 h):
#  1 hybrid insertion fine-tune (InsertFromHybrid-Large-V0 from model_5700) -> candidates on hybrid e2e seeds 42/7/123 -> 1001/2002
#  2 small Reorient -> hand-over records -> small insertion -> e2e (as medium)
#  3 large neighbour fine-tune (CarryNeighbors-Large-V0 from model_8800) -> layout-C stage-1 comparison
source ~/shelf_retrieval/experiments/day_1202/lib_serial.sh
cd ~/shelf_retrieval
log "QUEUE start"
H1=experiments/hybrid_ft; mkdir -p $H1/e2e
M8800=$LOGS/2026-11-28_16-59-28_carryfix3_large/model_8800.pt
# hybrid / all-RL pipeline run: hp <mode> <seed> <insert ckpt> <out> [extra]  (settings as the 12-02 evening eval: speed x0.5, diag on)
hp() { local M=$1 S=$2 I=$3 O=$4; shift 4; [ -f $O ] && return
  env HYB_MODE=$M HYB_SPEED=0.5 HYB_NO_DIAG=0 BASE3AX=1 TASK=Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 GEAR=keep timeout 3000 python -u scripts/curobo/hybrid_pipe.py \
    --fk_dir scripts/pipeline --seed $S --num_envs 256 --carry $M8800 --insert $I --headless "$@" --out $O > ${O%.pt}.out 2>&1; }
HYB="--after bridge_rl --joint_steps 0"
RLO="--after reorient_rl --reorient $V3 --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5"
seated() { python3 -c "
import torch, sys
v = [float(torch.load(f, weights_only=False)['seated'].float().mean()) * 100 for f in sys.argv[1:]]
print(round(sum(v) / len(v), 2))" "$@"; }

# ---------- 1. hybrid insertion fine-tune ----------
while ! grep -q "RECORD DONE" $H1/record/record.log 2>/dev/null; do sleep 60; done
python experiments/hybrid_ft/merge_hyb.py >> $NL 2>&1
python experiments/hybrid_ft/dist.py > $H1/dist.md 2> $H1/dist.err
log "1 cuRobo end states merged; distribution table -> $H1/dist.md"
# smoke tests of both new envs (16 envs, 2 iterations, resumed checkpoints load)
SM=experiments/day_1202/smoke; mkdir -p $SM
python -u scripts/rsl_rl/train.py --task Isaac-ShelfRetrieval-Place-InsertFromHybrid-Large-V0 --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_hybrid \
  --resume --load_run $INSRUN --checkpoint $INSCK > $SM/hybrid.log 2>&1; S1=$?
python -u scripts/rsl_rl/train.py --task Isaac-ShelfRetrieval-Place-CarryNeighbors-Large-V0 --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_neighbors \
  --resume --load_run 2026-11-28_16-59-28_carryfix3_large --checkpoint model_8800.pt > $SM/neighbors.log 2>&1; S3=$?
log "smoke: hybrid env exit $S1 ($(grep -c 'Learning iteration' $SM/hybrid.log) its), neighbours env exit $S3 ($(grep -c 'Learning iteration' $SM/neighbors.log) its)"

if [ $S1 = 0 ] && grep -q "Learning iteration" $SM/hybrid.log; then
  TI=Isaac-ShelfRetrieval-Place-InsertFromHybrid-Large-V0
  train_insert $TI insert_hybrid 4 $H1/train $(pwd)/$H1/record/train.pt $(pwd)/$H1/record/test.pt
  RUN=$(ls -d $LOGS/*_insert_hybrid | tail -1)
  C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$H1/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
  log "1 held-out top 4 (cuRobo test states, seed 42): $C"
  for s in 42 7 123; do  # baselines from the 12-02 evening eval (same settings)
    for t in hybrid rlonly; do for x in .pt _hyb.pt; do ln -sf $(realpath experiments/curobo_hybrid/eval/${t}_s$s$x) $H1/e2e/${t/hybrid/base}_s$s$x; done; done; done
  BEST=""; BM=-1
  for k in $C; do
    for s in 42 7 123; do hp hybrid $s $RUN/model_$k.pt $H1/e2e/ft${k}_s$s.pt $HYB; done
    m=$(seated $H1/e2e/ft${k}_s42.pt $H1/e2e/ft${k}_s7.pt $H1/e2e/ft${k}_s123.pt); log "1 candidate model_$k hybrid e2e 42/7/123 mean $m %"
    python3 -c "import sys; sys.exit(0 if $m > $BM else 1)" && { BEST=$k; BM=$m; }
  done
  log "1 best model_$BEST ($BM %, base model_5700 $(seated $H1/e2e/base_s42.pt $H1/e2e/base_s7.pt $H1/e2e/base_s123.pt) %)"
  echo $BEST > $H1/best.txt
  for s in 1001 2002; do
    hp hybrid $s $RUN/model_$BEST.pt $H1/e2e/ft${BEST}_s$s.pt $HYB
    hp hybrid $s $M5700 $H1/e2e/base_s$s.pt $HYB
    hp rlonly $s $M5700 $H1/e2e/rlonly_s$s.pt $RLO
  done
  log "1 5 seeds: ft model_$BEST $(seated $H1/e2e/ft${BEST}_s{42,7,123,1001,2002}.pt) % | base hybrid $(seated $H1/e2e/base_s{42,7,123,1001,2002}.pt) % | all-RL $(seated $H1/e2e/rlonly_s{42,7,123,1001,2002}.pt) %"
  python3 experiments/hybrid_ft/analyze_ft.py > $H1/compare.md 2> $H1/compare.err; log "1 analysis -> $H1/compare.md"
else
  log "1 SKIPPED: hybrid env smoke test failed (see $SM/hybrid.log)"
fi
log "STAGE 1 DONE"

# ---------- 2. small: Reorient -> hand-over records -> insertion -> e2e (as medium, 4 h + 4 h) ----------
g=small; G=Small; D=experiments/gear_small
TR=Isaac-ShelfRetrieval-Reorient-FromHandoff-$G-V3; TI=Isaac-ShelfRetrieval-Place-InsertFromBridge-$G-V0
log "== 2 small: Reorient (4 h) from $(python3 -c "import torch;print(len(torch.load('$D/record/handoff_train.pt',weights_only=False)['q']))") hand-off states"
train_reorient $TR reorient_$g 4 $D/reorient $(pwd)/$D/record/handoff_train.pt $(pwd)/$D/record/handoff_test.pt
RB=$(select_reorient $TR reorient_$g $D/reorient $(pwd)/$D/record/handoff_test.pt); RRUN=$(ls -d $LOGS/*_reorient_$g | tail -1)
if [ -n "$RB" ] && [ -f $RRUN/model_$RB.pt ]; then
  log "2 small Reorient best model_$RB"
  record_switch $g $RRUN/model_$RB.pt
  log "2 small hand-over states: $(python3 -c "import torch;print(len(torch.load('$D/record/switch_train.pt',weights_only=False)['q']), 'train /', len(torch.load('$D/record/switch_test.pt',weights_only=False)['q']), 'test')")"
  train_insert $TI insert_$g 4 $D/insert $(pwd)/$D/record/switch_train.pt $(pwd)/$D/record/switch_test.pt
  IB=$(select_insert $TI insert_$g $D/insert $(pwd)/$D/record/switch_test.pt); IRUN=$(ls -d $LOGS/*_insert_$g | tail -1)
  INS=$M5700; [ -n "$IB" ] && INS=$IRUN/model_$IB.pt
  log "2 small insertion best ${IB:-none (model_5700 kept)}"
  e2e $g $RRUN/model_$RB.pt $INS $D/e2e trained "42 7 123"
  e2e $g $RRUN/model_$RB.pt $M5700 $D/e2e reorient_only "42 7 123"
  log "2 small end to end: $(python3 -c "
import torch
for t in ('trained', 'reorient_only'):
    v = [float(torch.load(f'$D/e2e/{t}_s{s}.pt', weights_only=False)['seated'].float().mean()) * 100 for s in (42, 7, 123)]
    print(t, [round(x, 1) for x in v], 'mean', round(sum(v) / 3, 1), end=' | ')
") (transfer 0.1 %)"
else
  log "2 small: no Reorient checkpoint, chain stopped"
fi
log "STAGE 2 DONE"

# ---------- 3. large neighbour fine-tune (layout C) ----------
O=experiments/neighbors; mkdir -p $O/eval
if [ $S3 = 0 ] && grep -q "Learning iteration" $SM/neighbors.log; then
  python -u scripts/rsl_rl/train.py --task Isaac-ShelfRetrieval-Place-CarryNeighbors-Large-V0 --num_envs 256 --seed 42 --headless --max_iterations 30000 \
    --run_name carry_neighbors env.rewards.action_rate.weight=-0.005 agent.save_interval=50 \
    --resume --load_run 2026-11-28_16-59-28_carryfix3_large --checkpoint model_8800.pt > $O/train_console.log 2>&1 &
  TP=$!; sleep 1; log "3 train carry_neighbors pid $TP (max 4 h)"
  RO_OUT=$(pwd)/$O EVAL_EVERY=0 python -u experiments/day_1202/monitor_ro_serial.py $TP $O/train_console.log carry_neighbors 4 > $O/monitor_console.log 2>&1
  log "3 train done: $(tail -1 $O/progress.log | cut -c1-160)"
  NRUN=$(ls -d $LOGS/*_carry_neighbors | tail -1)
  mc() { local CK=$1 S=$2 OTH=$3 OUT=$4; [ -f $OUT ] && return
    MC_CKPT=$CK timeout 1800 python -u experiments/seq_prep/multi_carry.py --gear large --layout C --others $OTH --seed $S --num_envs 64 --out $OUT > ${OUT%.pt}.out 2>&1; }
  score() { python3 -c "
import torch, sys
v = []
for f in sys.argv[1:]:
    d = torch.load(f, weights_only=False); ok = d['handed'].bool()
    for o in d['others']:
        s0, s1 = d['start_oth'][o], d['end_oth'][o]; dsp = (s1[:, :2] - s0[:, :2]).norm(dim=1)
        tl = torch.rad2deg(torch.acos((1 - 2 * (s1[:, 4] ** 2 + s1[:, 5] ** 2)).clamp(-1, 1)))
        ok &= (dsp < 0.02) & (tl < 30)
    v.append(float(ok.float().mean()) * 100)
print(round(sum(v) / len(v), 2))" "$@"; }
  SAVED=$(ls $NRUN/model_*.pt | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n); LAST=$(echo "$SAVED" | tail -1)
  CK3=$( (echo "$SAVED" | awk '$1 % 1000 == 0 && $1 > 8800'; echo $LAST) | sort -n | uniq)
  BEST3=""; BS=-1
  for k in $CK3; do
    mc $NRUN/model_$k.pt 42 medium,small $O/eval/chain_ft${k}_s42.pt; sc=$(score $O/eval/chain_ft${k}_s42.pt)
    log "3 candidate model_$k layout C seed 42: clean hand-off (handed, neighbours < 20 mm, not tipped) $sc %"
    python3 -c "import sys; sys.exit(0 if $sc > $BS else 1)" && { BEST3=$k; BS=$sc; }
  done
  echo $BEST3 > $O/best.txt; log "3 best model_$BEST3 ($BS % on seed 42)"
  for s in 7 123; do mc $NRUN/model_$BEST3.pt $s medium,small $O/eval/chain_ft${BEST3}_s$s.pt; done
  for s in 42 7 123; do mc $NRUN/model_$BEST3.pt $s none $O/eval/solo_ft${BEST3}_s$s.pt; mc $M8800 $s medium,small $O/eval/chain_8800_s$s.pt; mc $M8800 $s none $O/eval/solo_8800_s$s.pt; done
  python3 experiments/neighbors/analyze_nb.py > $O/compare.md 2> $O/compare.err; log "3 analysis -> $O/compare.md"
else
  log "3 SKIPPED: neighbours env smoke test failed (see $SM/neighbors.log)"
fi
log "QUEUE DONE"
