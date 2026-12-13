#!/bin/bash
# E-medium (user item 4): model_12000 fine-tuned further on the cuRobo-end states of the planner adopted in B (re-recorded if v1-first,
# else the 12-03 v2 records it was trained on).
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
O=$Q6/E_medium; mkdir -p $O; read AP APL AI AM < $Q6/adopted_medium.txt
if [ "$APL" = v1f ]; then SD=$O/record; record_states medium $SD || { log "E_medium: record failed"; exit 1; }
else SD=experiments/hybrid_medium/record; log "E_medium: planner v2 kept in B -> existing v2 cuRobo-end states $SD"; fi
e_ft medium Medium E_medium 2026-12-03_05-27-15_insert_hybrid_medium model_12000.pt $SD
log "STAGE E_medium DONE"
