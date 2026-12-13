#!/bin/bash
# 12-06 queue helpers (user plan 12-03 ~20:30): lib3 + log experiments/day_1206/queue.log + deadline 12-06 20:00 (no new numbers after it).
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
NL=experiments/day_1206/queue.log; Q6=experiments/day_1206
DL=$(date -d "2026-12-06 20:00" +%s)
left_min() { echo $(( (DL - $(date +%s)) / 60 )); }
# hpg6 = hpg (lib3) that refuses to start a run that could end after the deadline (timeout 50 min)
hpg6() { [ "$(left_min)" -gt 50 ] || { log "DEADLINE: skipped hpg $1 $2 $3 -> $5"; return 1; }; hpg "$@"; }
mean5() { seated "$1"_s{42,7,123,1001,2002}.pt; }

# ---- adopted result per gear: $Q6/adopted_<g>.txt = "<result prefix> <planner v1f|v2> <insertion ckpt> <5-seed mean>" ----
allrl_of() { case $1 in large) echo experiments/hybrid_ft/e2e/rlonly;; *) echo experiments/hybrid_$1/e2e/rlonly;; esac; }
adopted_init_large() { [ -f $Q6/adopted_large.txt ] || echo "experiments/hybrid_v2/e2e/v1f v1f $M9200 $(mean5 experiments/hybrid_v2/e2e/v1f)" > $Q6/adopted_large.txt; }

# record_states <g> <out dir>: cuRobo end states with the gear's adopted planner, training seeds 9001-9010 / test 9011-9012 (as lib3 hybrid_gear a.)
record_states() { local g=$1 R=$2 AP APL AI AM XV=(); read AP APL AI AM < $Q6/adopted_$g.txt; [ "$APL" = v1f ] && XV=(V2_V1FIRST=1); mkdir -p $R
  log "record $g ($APL planner) -> $R start"
  for s in $(seq 9001 9012); do hpg6 $g hybrid $s $AI $R/pipe_s$s.pt "${XV[@]}" RECORD_BRIDGE=$R/rec_s$s.pt || return 1
    echo "[$(date '+%m-%d %H:%M')] seed $s: $(grep -h '^RECORDED\|^RESULT seated\|^HYBRID mode' $R/pipe_s$s.out | cut -c1-110 | tr '\n' ' ')" >> $R/record.log; done
  python experiments/hybrid_gears/merge.py $R >> $NL 2>&1; log "record $g end"; }

# e_ft <g> <G> <tag> <load_run> <ckpt file> <states dir>: insertion fine-tune (train_insert_from recipe: LR 5e-5 fixed, entropy 0.001, 256 envs,
# action_rate -0.005) on <states dir>/train.pt (held-out test.pt), up to 4 h (less if the deadline needs it); top 4 held-out (seed 42) ->
# hybrid e2e 42 / 7 / 123 with the adopted planner -> best -> 1001 / 2002; adopted only if the 5-seed mean > the adopted one.
e_ft() { local g=$1 G=$2 tag=$3 LR_=$4 CK=$5 SD=$6 O=$Q6/$3 AP APL AI AM XV=(); mkdir -p $O/e2e
  read AP APL AI AM < $Q6/adopted_$g.txt; [ "$APL" = v1f ] && XV=(V2_V1FIRST=1)
  local H=$(python3 -c "print(round(min(4.0, ($(left_min) - 200) / 60), 2))")
  python3 -c "import sys; sys.exit(0 if $H >= 1 else 1)" || { log "$tag: DEADLINE, < 1 h left for training, not started"; return 1; }
  local TI=Isaac-ShelfRetrieval-Place-InsertFromHybrid-$G-V0 RN=insert_e_$tag
  log "$tag train start (from $LR_/$CK, states $SD, planner $APL, max $H h)"
  train_insert_from $TI $RN $H $O/train $(pwd)/$SD/train.pt $(pwd)/$SD/test.pt $LR_ $CK
  local RUN=$(ls -d $LOGS/*_$RN | tail -1)
  local C=$(python3 - <<PY
import glob, json, re
r = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob("$O/train/evals/ev_ro_*_s42.json")}
print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:4]))
PY
)
  log "$tag train end; held-out top 4 (seed 42): $C"
  local BEST="" BM=-1 k s m
  for k in $C; do
    for s in 42 7 123; do hpg6 $g hybrid $s $RUN/model_$k.pt $O/e2e/ft${k}_s$s.pt "${XV[@]}"; done
    [ -f $O/e2e/ft${k}_s123.pt ] || continue
    m=$(seated $O/e2e/ft${k}_s{42,7,123}.pt); log "$tag candidate model_$k hybrid e2e 42/7/123 mean $m %"
    if python3 -c "import sys; sys.exit(0 if float('$m') > float('$BM') else 1)"; then BEST=$k; BM=$m; fi
  done
  [ -n "$BEST" ] || { log "$tag: no candidate evaluated"; return 1; }
  for s in 1001 2002; do hpg6 $g hybrid $s $RUN/model_$BEST.pt $O/e2e/ft${BEST}_s$s.pt "${XV[@]}"; done
  [ -f $O/e2e/ft${BEST}_s2002.pt ] || { log "$tag: best model_$BEST not confirmed on 1001/2002 (deadline)"; return 1; }
  local M5=$(mean5 $O/e2e/ft$BEST)
  python3 experiments/hybrid_gears/compare.py --title "$g: $tag fine-tuned model_$BEST vs adopted before ($(basename $AI), planner $APL) vs all-RL" \
    --row "$tag model_$BEST=$O/e2e/ft$BEST" --row "adopted before ($(basename $AI))=$AP" --row "all-RL=$(allrl_of $g)" --json $O/compare.json > $O/compare.md 2> $O/compare.err
  echo "$RUN/model_$BEST.pt" > $O/best.txt
  if python3 -c "import sys; sys.exit(0 if float('$M5') > float('$AM') else 1)"; then
    echo "$O/e2e/ft$BEST $APL $RUN/model_$BEST.pt $M5" > $Q6/adopted_$g.txt; echo $g >> $Q6/changed_gears.txt; log "$tag ADOPTED model_$BEST: 5 seeds $M5 % > $AM %"
  else log "$tag not adopted: model_$BEST 5 seeds $M5 % <= adopted $AM %"; fi
  python3 experiments/day_1206/report_e.py $tag $g $O "$LR_/$CK" $SD "$AM" "$(basename $AI)" > /dev/null; }
