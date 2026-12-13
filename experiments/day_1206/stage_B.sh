#!/bin/bash
# B (user item 1): medium / small hybrid with planner v2 + V2_V1FIRST=1 (as large stage 4), insertion unchanged (hybrid_<g>/best.txt:
# medium model_12000, small model_12350), seeds 42 / 7 / 123 / 1001 / 2002. Planner adopted per gear only if the 5-seed mean is higher
# than the current v2 value -> B/planner_<g>.txt (v1f | v2), read by the E stages.
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
for g in medium small; do
  I=$(cat experiments/hybrid_$g/best.txt); k=$(basename $I .pt | sed 's/model_//'); P=experiments/hybrid_$g/e2e/ft$k; O=$Q6/B/$g; mkdir -p $O
  log "B $g start (insertion model_$k, V2_V1FIRST=1)"
  for s in 42 7 123 1001 2002; do hpg6 $g hybrid $s $I $O/v1f_s$s.pt V2_V1FIRST=1; done
  python3 experiments/hybrid_gears/compare.py --title "$g: hybrid planner v2 v1-first vs v2 (same insertion model_$k) vs all-RL" \
    --row "hybrid v2 v1-first + model_$k=$O/v1f" --row "hybrid v2 + model_$k=$P" --row "all-RL=experiments/hybrid_$g/e2e/rlonly" \
    --json $O/compare.json > $O/compare.md 2> $O/compare.err
  A=$(mean5 $O/v1f); C=$(mean5 $P)
  if python3 -c "import sys; sys.exit(0 if float('$A') > float('$C') else 1)" 2>/dev/null; then
    echo v1f > $Q6/B/planner_$g.txt; echo "$O/v1f v1f $I $A" > $Q6/adopted_$g.txt; echo $g >> $Q6/changed_gears.txt
  else echo v2 > $Q6/B/planner_$g.txt; echo "$P v2 $I $C" > $Q6/adopted_$g.txt; fi
  log "B $g end: v1-first $A % vs v2 $C % -> planner $(cat $Q6/B/planner_$g.txt) | $O/compare.md"
done
python3 experiments/day_1206/report_b.py > /dev/null 2>> $Q6/B/report.err
log "STAGE B DONE"
