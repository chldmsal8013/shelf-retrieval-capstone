#!/bin/bash
# 12-16: RM rerun after GF (the first RM smoke failed: Hydra needs float weights, -150 -> -150.0; fixed in stage_ft2.sh), then the final table again.
source ~/shelf_retrieval/experiments/day_1214/lib14.sh
while pgrep -f "queue_1216[.]sh" > /dev/null; do sleep 60; done; while gpu_busy; do sleep 60; done
log "QUEUE-1216b start (RM rerun)"
bash $Q14/stage_ft2.sh RM > $Q14/stage_RM.out 2>&1; log "QUEUE-1216b: RM exit $?"
python3 $Q14/make_final_1214.py experiments/2026-12-14_final_comparison.md >> $NL 2>&1; log "QUEUE-1216b DONE (final table rewritten)"
