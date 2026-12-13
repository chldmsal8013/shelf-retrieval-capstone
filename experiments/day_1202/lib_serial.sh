#!/bin/bash
# 12-02 SERIAL COPY of night_1201/lib.sh (user: one sim at a time): every xargs lane count 1, monitors without in-training evals (post-run every 500), log experiments/day_1202/queue.log.
cd ~/shelf_retrieval
LOGS=logs/rsl_rl/shelf_retrieval_ur5
V3RUN=2026-12-01_04-20-42_reorient_v3; V3CK=model_10600.pt
INSRUN=2026-11-30_13-55-08_insert_bridge_v0; INSCK=model_5700.pt
M5700=$LOGS/$INSRUN/$INSCK; V3=$LOGS/$V3RUN/$V3CK
N=experiments/night_1201; NL=experiments/day_1202/queue.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $NL; }

carry_of() { case $1 in
  large)  echo "Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0 $LOGS/2026-11-28_16-59-28_carryfix3_large/model_8800.pt";;
  medium) echo "Isaac-ShelfRetrieval-Place-CarryFix-V0 $LOGS/2026-11-27_01-35-39_carryfix_medium/model_4600.pt";;
  small)  echo "Isaac-ShelfRetrieval-Place-CarryFix-Small-V0 $LOGS/2026-11-27_10-26-51_carryfix_small/model_6500.pt";; esac; }

# pipe <gear> <seed> <reorient ckpt> <insert ckpt> <out prefix> [extra pipe_reorient args]; env RECORD_HANDOFF / RECORD_SWITCH pass through.
# Hand-over: V3 range (or 200-step budget) unless extra args override (e.g. --ro_switch best_restore).
pipe() { local g=$1 s=$2 RO=$3 INS=$4 o=$5; shift 5; local T C R=""; read T C <<< "$(carry_of $g)"; [ $g = small ] && R="RAMP=25 RAMP_FROM=0.63"
  [ -f $o.pt ] && return
  env $R BASE3AX=1 BASE3AX_AXLE=$g TASK=$T GEAR=keep timeout 3000 python -u experiments/reorient/pipe_reorient.py --fk_dir scripts/pipeline --seed $s --num_envs 256 \
    --carry $C --after reorient_rl --reorient $RO --insert $INS --ro_region 0.02 0.40 0.50 12 0.3 --ro_free_w3 --score_scales 10 20 4 0.5 "$@" --out $o.pt > $o.out 2>&1; }
export -f pipe carry_of; export LOGS

# record_handoff <gear> <lanes>: carry hand-off states, seeds 7001-7012 (train 7001-7010, test 7011-7012) -> gear_<g>/record/handoff_{train,test}.pt
record_handoff() { local g=$1 P=${2:-4} D=experiments/gear_$1/record; mkdir -p $D
  for s in $(seq 7001 7012); do echo $s; done | xargs -P 1 -I{} bash -c "RECORD_HANDOFF=$D/hrec_s{}.pt pipe $g {} $V3 $M5700 $D/hrec_s{}.pipe"
  python experiments/insert_handoff/merge.py $D/handoff_train.pt $(for s in $(seq 7001 7010); do echo $D/hrec_s$s.pt; done) >> $NL 2>&1
  python experiments/insert_handoff/merge.py $D/handoff_test.pt $D/hrec_s7011.pt $D/hrec_s7012.pt >> $NL 2>&1; }

# record_switch <gear> <reorient ckpt>: hand-over states of the gear's Reorient policy (V3-range switch or budget), seeds 8001-8012
# (train 8001-8010, test 8011-8012) -> gear_<g>/record/switch_{train,test}.pt (held at the switch; inhand := in-hand at the carry hand-off)
record_switch() { local g=$1 RO=$2 D=experiments/gear_$1/record; mkdir -p $D
  for s in $(seq 8001 8012); do echo $s; done | xargs -P 1 -I{} bash -c "RECORD_SWITCH=$D/srec_s{}.pt pipe $g {} $RO $M5700 $D/srec_s{}.pipe"
  python - >> $NL 2>&1 <<PY
import torch, os
D = "$D"
def m(seeds, name):
    L = [torch.load(f"{D}/srec_s{s}.pt", weights_only=False) for s in seeds if os.path.exists(f"{D}/srec_s{s}.pt")]; L = [d for d in L if d]
    K = [k for k, v in L[0].items() if torch.is_tensor(v) and v.dim() >= 1 and k != "peg_xy"]
    o = {k: torch.cat([d[k] for d in L]) for k in K}; keep = o["held"].bool(); o = {k: v[keep] for k, v in o.items()}
    o["inhand_switch"] = o["inhand"].clone(); o["inhand"] = o["inhand_handoff"].clone(); o["joint_names"] = L[0]["joint_names"]
    torch.save(o, f"{D}/{name}.pt"); print("$g", name, len(o["q"]), "held switch states")
m(range(8001, 8011), "switch_train"); m(range(8011, 8013), "switch_test")
PY
}

# train_reorient <task> <run name> <hours> <out dir> <train states> <test states>: from Reorient V3 model_10600, LR 2e-4 fixed (as V3);
# monitor_ro.py (V3-range held-out success every 100 iterations; NaN / blowup / time stops), blocks until the monitor ends.
train_reorient() { local T=$1 RN=$2 H=$3 O=$4 TR=$5 TE=$6; mkdir -p $O
  SHELF_HANDOFF_STATES=$TR python -u scripts/rsl_rl/train.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 30000 --run_name $RN \
    env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.0002 \
    --resume --load_run $V3RUN --checkpoint $V3CK > $O/train_console.log 2>&1 &
  local TP=$!; sleep 1; log "train $RN pid $TP ($T, max $H h)"
  RO_OUT=$(pwd)/$O RO_TASK=$T SHELF_HANDOFF_STATES=$TE EVAL_EVERY=500 python -u experiments/day_1202/monitor_ro_serial.py $TP $O/train_console.log $RN $H > $O/monitor_console.log 2>&1
  log "train $RN done: $(tail -1 $O/progress.log | cut -c1-160)"; }

# select_reorient <task> <run name> <out dir> <test states> -> echo best iteration (top 4 on seed 42 -> 3-seed mean, select_ro.py score)
select_reorient() { local T=$1 RN=$2 O=$3 TE=$4 RUN=$(ls -d $LOGS/*_$2 | tail -1)
  export RO_OUT=$(pwd)/$O
  local C=$(python3 experiments/reorient/select_ro.py top 4)
  for k in $C; do for s in 7 123; do echo "$k $s"; done; done | xargs -P 1 -L 1 bash -c "[ -f $O/evals/ev_\$0_s\$1.json ] || SHELF_HANDOFF_STATES=$TE timeout 2400 python -u experiments/reorient/eval_reorient.py --task $T --policy $RUN/model_\$0.pt --seed \$1 --num_envs 256 --out $O/evals/ev_\$0_s\$1.json > $O/evals/ev_\$0_s\$1.out 2>&1"
  local B=$(python3 experiments/reorient/select_ro.py best $C 2>/dev/null)
  [ -z "$B" ] && B=$(ls $RUN/model_*.pt | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  python3 experiments/reorient/select_ro.py show $C >> $O/post.log 2>&1; echo "candidates $C best $B" >> $O/post.log; echo $B; }

# train_insert <task> <run name> <hours> <out dir> <train states> <test states>: from InsertFromBridge model_5700, LR 5e-5 fixed (as insert_mix V2)
train_insert() { local T=$1 RN=$2 H=$3 O=$4 TR=$5 TE=$6; mkdir -p $O
  SHELF_BRIDGE_STATES=$TR python -u scripts/rsl_rl/train.py --task $T --num_envs 256 --seed 42 --headless --max_iterations 30000 --run_name $RN \
    env.rewards.action_rate.weight=-0.005 agent.save_interval=50 agent.algorithm.entropy_coef=0.001 agent.algorithm.schedule=fixed agent.algorithm.learning_rate=0.00005 \
    --resume --load_run $INSRUN --checkpoint $INSCK > $O/train_console.log 2>&1 &
  local TP=$!; sleep 1; log "train $RN pid $TP ($T, max $H h)"
  INS_OUT=$(pwd)/$O INS_TASK=$T INS_TESTS="ro=$TE" EVAL_EVERY=500 python -u experiments/day_1202/monitor_ins_serial.py $TP $O/train_console.log $RN $H > $O/monitor_console.log 2>&1
  log "train $RN done: $(tail -1 $O/progress.log | cut -c1-160)"; }

# select_insert <task> <run name> <out dir> <test states> -> echo best iteration (top 4 seated on seed 42 -> 3-seed mean)
select_insert() { local T=$1 RN=$2 O=$3 TE=$4 RUN=$(ls -d $LOGS/*_$2 | tail -1)
  local C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
  for k in $C; do for s in 7 123; do echo "$k $s"; done; done | xargs -P 1 -L 1 bash -c "[ -f $O/evals/ev_ro_\$0_s\$1.json ] || SHELF_BRIDGE_STATES=$TE timeout 2400 python -u experiments/insert_bridge/eval_release.py --task $T --ckpt $RUN/model_\$0.pt --seed \$1 --num_envs 256 --out $O/evals/ev_ro_\$0_s\$1.json > $O/evals/ev_ro_\$0_s\$1.out 2>&1"
  python3 - <<PY
import json, os
best, bm = None, -1
with open("$O/post.log", "a") as L:
    for k in "$C".split():
        v = [json.load(open(f)) ["seated"] for s in (42, 7, 123) if os.path.exists(f := f"$O/evals/ev_ro_{k}_s{s}.json")]
        if len(v) == 3:
            L.write(f"{k} seated {[round(x, 1) for x in v]} mean {sum(v) / 3:.1f}\n")
            if sum(v) / 3 > bm: best, bm = k, sum(v) / 3
    L.write(f"candidates $C best {best}\n")
print(best or "")
PY
}

# e2e <gear> <reorient ckpt> <insert ckpt> <out dir> <tag> "<seeds>" [extra pipe args]
e2e() { local g=$1 RO=$2 INS=$3 O=$4 TAG=$5 SEEDS=$6; shift 6; mkdir -p $O; export RO INS O TAG g; local X="$*"; export X
  for s in $SEEDS; do echo $s; done | xargs -P 1 -I{} bash -c 'pipe $g {} $RO $INS $O/${TAG}_s{} $X'; }
export -f e2e
