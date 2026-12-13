#!/bin/bash
# 12-02 sequential-task readiness (steps 2-3), GPU part. Starts only after the 12-01 night queue is over (NIGHT DONE in night.log, or
# night.sh gone): a second sim process roughly halves the queue's training speed (3.5 -> 8.5 s per iteration, measured 12-01 18:45 with
# an 8-env smoke), and the queue's training stages are time-capped.
cd ~/shelf_retrieval
D=experiments/seq_prep; LOGS=logs/rsl_rl/shelf_retrieval_ur5; NL=experiments/night_1201/night.log; QPID=${QPID:-3812580}
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $D/run.log; }
log "waiting for the night queue (pid $QPID)"
while ! grep -q "NIGHT DONE" $NL && kill -0 $QPID 2>/dev/null; do sleep 300; done
sleep 60; log "night queue over: $(tail -1 $NL | cut -c1-120)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $D/run.log

# ---- step 2: CarryFix carry on the shared floor, 64 envs x seeds 42 / 7, layouts A / B / C
mkdir -p $D/runs
mc() { [ -f $D/runs/$1.pt ] || timeout 1500 python -u $D/multi_carry.py --num_envs 64 "${@:2}" --out $D/runs/$1.pt > $D/runs/$1.out 2>&1; }
chain() { local L=$1 s=$2  # large (medium + small on the floor) -> medium (small on the floor, start = poses after the large stage) -> small
  mc chain_${L}_s${s}_L --gear large --layout $L --seed $s --others medium,small
  mc chain_${L}_s${s}_M --gear medium --layout $L --seed $s --others small --init_from $D/runs/chain_${L}_s${s}_L.pt
  mc chain_${L}_s${s}_S --gear small --layout $L --seed $s --init_from $D/runs/chain_${L}_s${s}_M.pt; }
solo() { mc solo_${1}_s${2}_${3:0:1} --gear $3 --layout $1 --seed $2; }
export -f mc chain solo; export D
{ for L in A B C; do for s in 42 7; do echo "chain $L $s"; for g in large medium small; do echo "solo $L $s $g"; done; done; done; } | xargs -P 3 -L 1 bash -c '$0 "$@"'
log "step 2 runs done: $(ls $D/runs/*.pt | wc -l) files"

# ---- step 3: medium all-RL chain with the large gear seated (256 envs, seeds 42 / 7 / 123), same arguments as the night queue's
# "trained" end to end (baseline = experiments/gear_medium/e2e/trained_s*.pt). Extra: small chain with large + medium seated.
pick() {  # pick <gear> -> "RO INS BASELINE_PREFIX" from the night queue (fallback: large V3 + model_5700 = transfer runs)
  local g=$1 RB=$(grep -o "$1 Reorient best model_[0-9]*" $NL | tail -1 | grep -o "[0-9]*$") IB=$(grep -o "$1 insertion best [0-9]*" $NL | tail -1 | grep -o "[0-9]*$")
  local INS=$LOGS/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt
  if [ -n "$RB" ] && ls experiments/gear_$g/e2e/trained_s42.pt >/dev/null 2>&1; then
    [ -n "$IB" ] && INS=$(ls -d $LOGS/*_insert_$g | tail -1)/model_$IB.pt
    echo "$(ls -d $LOGS/*_reorient_$g | tail -1)/model_$RB.pt $INS experiments/gear_$g/e2e/trained"
  else echo "$LOGS/2026-12-01_04-20-42_reorient_v3/model_10600.pt $INS experiments/transfer_gears/runs/$g"; fi; }
carry_of() { case $1 in
  medium) echo "Isaac-ShelfRetrieval-Place-CarryFix-V0 $LOGS/2026-11-27_01-35-39_carryfix_medium/model_4600.pt";;
  small)  echo "Isaac-ShelfRetrieval-Place-CarryFix-Small-V0 $LOGS/2026-11-27_10-26-51_carryfix_small/model_6500.pt";; esac; }
seated_run() { local g=$1 SE=$2 s=$3 RO=$4 INS=$5 T C R=""; read T C <<< "$(carry_of $g)"; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
  local o=$D/seated/${g}_with_${SE/,/+}_s$s; [ -f $o.pt ] && return
  env $R SEATED=$SE BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep timeout 3000 python -u $D/seq_insert.py --fk_dir scripts/pipeline --seed $s --num_envs 256 \
    --carry $C --after reorient_rl --reorient $RO --insert $INS --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5 --out $o.pt > $o.out 2>&1; }
export -f seated_run carry_of; export LOGS
mkdir -p $D/seated
read RM IM BM <<< "$(pick medium)"; read RS IS BS <<< "$(pick small)"
log "step 3 medium: reorient $RM insert $IM baseline $BM | extra small: reorient $RS insert $IS baseline $BS"
echo "medium $RM $IM $BM" > $D/seated/models.txt; echo "small $RS $IS $BS" >> $D/seated/models.txt
{ for s in 42 7 123; do echo "medium large $s $RM $IM"; done; for s in 42 7 123; do echo "small large,medium $s $RS $IS"; done; } | xargs -P 3 -L 1 bash -c 'seated_run "$@"' _
log "step 3 runs done"
python3 $D/analyze.py > $D/results.md 2> $D/analyze.err; log "analysis -> $D/results.md"
log "SEQ PREP DONE"
