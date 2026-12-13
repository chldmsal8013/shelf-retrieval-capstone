#!/bin/bash
# E-large (user item 3): large hybrid cuRobo-end states re-recorded with planner v2 + V2_V1FIRST=1 (model_9200 was fine-tuned on v1-planner
# ends, 12-02), then model_9200 fine-tuned on them. Adopted only if the 5-seed mean beats the current 55.7 % (v1-first + model_9200).
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
adopted_init_large; SD=$Q6/E_large/record
record_states large $SD || { log "E_large: record failed"; exit 1; }
e_ft large Large E_large 2026-12-02_14-36-46_insert_hybrid model_9200.pt $SD
log "STAGE E_large DONE"
