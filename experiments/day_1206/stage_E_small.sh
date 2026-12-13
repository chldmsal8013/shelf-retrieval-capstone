#!/bin/bash
# E-small (user item 2): small hybrid insertion fine-tune from the low-start Small-3Axle model_200 (100 % from low starts), converted to the
# InsertFromHybrid-Small layout by init_small200.py (43 -> 45 obs, 7 -> 6 actions, axle / default-pose bias shift; checkpoint in
# logs/.../2026-12-03_20-30-00_init_small200_hybrid). States: cuRobo ends of the planner adopted in B (re-recorded if v1-first, else the
# 12-03 v2 records). Compared with model_12350 (adopted unless the 5-seed mean is higher).
source ~/shelf_retrieval/experiments/day_1206/lib6.sh
O=$Q6/E_small; mkdir -p $O; read AP APL AI AM < $Q6/adopted_small.txt
if [ "$APL" = v1f ]; then SD=$O/record; record_states small $SD || { log "E_small: record failed"; exit 1; }
else SD=experiments/hybrid_small/record; log "E_small: planner v2 kept in B -> existing v2 cuRobo-end states $SD"; fi
INIT=2026-12-03_20-30-00_init_small200_hybrid; TI=Isaac-ShelfRetrieval-Place-InsertFromHybrid-Small-V0
for c in "$LOGS/$INIT/model_200.pt init200" "$AI adopted"; do set -- $c
  [ -f $O/start_$2.json ] || SHELF_BRIDGE_STATES=$(pwd)/$SD/test.pt timeout 2400 python -u experiments/insert_bridge/eval_release.py --task $TI --ckpt $1 --seed 42 --num_envs 256 --out $O/start_$2.json > $O/start_$2.out 2>&1; done
log "E_small start point, held-out seated (seed 42): converted model_200 $(python3 -c "import json;print(round(json.load(open('$O/start_init200.json'))['seated'],1))" 2>/dev/null) % | $(basename $AI) $(python3 -c "import json;print(round(json.load(open('$O/start_adopted.json'))['seated'],1))" 2>/dev/null) %"
SHELF_BRIDGE_STATES=$(pwd)/$SD/train.pt python -u scripts/rsl_rl/train.py --task $TI --num_envs 16 --seed 1 --headless --max_iterations 2 --run_name smoke_e_small \
  --resume --load_run $INIT --checkpoint model_200.pt > $O/smoke.log 2>&1 || { log "E_small: smoke test failed ($O/smoke.log), stopped"; exit 1; }
e_ft small Small E_small $INIT model_200.pt $SD
log "STAGE E_small DONE"
