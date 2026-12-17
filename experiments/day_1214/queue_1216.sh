#!/bin/bash
# 12-16 (user: "1,2,3번 다 해줘"): RM (all-RL medium Reorient, drop penalties) -> GF (hybrid medium insertion with friction 1.0) -> final table again.
source ~/shelf_retrieval/experiments/day_1214/lib14.sh
while gpu_busy; do sleep 60; done
log "QUEUE-1216 start"
bash $Q14/stage_ft.sh RM > $Q14/stage_RM.out 2>&1; log "QUEUE-1216: RM exit $?"
bash $Q14/stage_ft.sh GF > $Q14/stage_GF.out 2>&1; log "QUEUE-1216: GF exit $?"
python3 $Q14/make_final_1214.py experiments/2026-12-14_final_comparison.md >> $NL 2>&1; log "QUEUE-1216 DONE (final table rewritten)"
