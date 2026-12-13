#!/bin/bash
# stage 2 (user item 2): medium hybrid: CarryFix model_4600 -> cuRobo v2 (medium gear attached, medium axle) -> medium insertion
# (Insert-medium model_8800, as the medium all-RL) fine-tuned from the cuRobo end states (4 h) -> 5 seeds vs medium all-RL.
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
hybrid_gear medium Medium
log "STAGE 2 (medium hybrid) DONE"
