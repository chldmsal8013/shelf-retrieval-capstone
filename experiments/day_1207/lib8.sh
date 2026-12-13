#!/bin/bash
# 12-07 queue helpers (user request 12-06 ~15:00): lib7 (hpg6 / hpgR / mean5 / seated ...) with
#   log -> experiments/day_1207/queue.log, state dir Q7 = experiments/day_1207 (copies of the 12-06 adopted_*.txt; day_1206 is not changed),
#   deadline 12-07 13:00 (no stage whose 5-seed evaluation cannot end before it), training stopped by 12-07 11:30 at the latest.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
NL=experiments/day_1207/queue.log; Q7=experiments/day_1207
DL=$(date -d "2026-12-07 13:00" +%s); TL=$(date -d "2026-12-07 11:30" +%s)
left_min() { echo $(( (DL - $(date +%s)) / 60 )); }
train_hours() { python3 -c "print(round(max(0, min($1, ($TL - $(date +%s)) / 3600, ($(left_min) - 100) / 60)), 2))"; }  # <max h>
cur_allrl() { if [ -f $Q7/adopted_allrl_$1.txt ]; then cut -d' ' -f1 $Q7/adopted_allrl_$1.txt; else allrl_of $1; fi; }      # result prefix
cur_allrl_ins() { if [ -f $Q7/adopted_allrl_$1.txt ]; then cut -d' ' -f2 $Q7/adopted_allrl_$1.txt; else ins_allrl_of $1; fi; }
