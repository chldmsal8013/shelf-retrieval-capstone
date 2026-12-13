#!/bin/bash
# stage 4 (12-03 05:20, replaces the skipped all-RL hover fine-tune): large hybrid planner v2 with V2_V1FIRST=1 (no training).
# Stage 1 showed v2 49.8 % < v1 52.3 %: same start, different goal than v1 -> model_9200 insertion 76 -> 62 % (it was fine-tuned on v1
# goals). v1-first tries v1's goal first when it passes the v2 floor / collision checks; the v2 yaw candidates and the escape stay as
# fallbacks. Same 5 seeds.
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
R=experiments/hybrid_v2; mkdir -p $R/e2e
for s in 42 7 123 1001 2002; do hpg large hybrid $s $M9200 $R/e2e/v1f_s$s.pt V2_V1FIRST=1; done
log "4 large v2 v1-first 5 seeds: $(seated $R/e2e/v1f_s{42,7,123,1001,2002}.pt) % (v2 49.84, v1 52.27)"
python3 experiments/hybrid_gears/compare.py --title "large: hybrid planner v2 with v1-first goal vs v2 vs v1 (same insertion model_9200) vs all-RL" \
  --row "hybrid v2 v1-first + model_9200=$R/e2e/v1f" --row "hybrid v2 + model_9200=$R/e2e/v2" --row "hybrid v1 + model_9200=experiments/hybrid_ft/e2e/ft9200" \
  --row "all-RL (V3)=experiments/hybrid_ft/e2e/rlonly" --json $R/compare_v1first.json > $R/compare_v1first.md 2> $R/compare_v1first.err
log "4 large comparison -> $R/compare_v1first.md"
log "STAGE 4 DONE"
