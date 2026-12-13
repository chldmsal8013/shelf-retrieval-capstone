#!/bin/bash
# G (user item ①, 12-03): auto-release condition sweep, evaluation only. Tilt limit 10 / 15 / 20 deg x release-band z lower bound
# 0.326 (as before) / 0.318; xy < 4 mm, band top 0.340, grace unchanged. Large all-RL (carry model_8800 -> Reorient V3 -> insertion
# model_5700) and large hybrid (planner v2 + V2_V1FIRST=1, insertion model_9200), seeds 42 / 7 / 123 / 1001 / 2002, 256 envs.
# 10 deg / 0.326 = the existing results (experiments/hybrid_ft/e2e/rlonly, experiments/hybrid_v2/e2e/v1f); seed 42 of it is rerun
# through the wrapper as a check that the defaults reproduce them. Report -> experiments/<date>_release_sweep.md.
source ~/shelf_retrieval/experiments/day_1206/lib7.sh
O=$Q6/G; mkdir -p $O/allrl $O/hyb
python3 experiments/day_1206/make_final_1206b.py experiments/2026-12-06_final_comparison.md > /dev/null 2> $Q6/G_final.err && log "G: final table regenerated with the planner note (make_final_1206b.py)"
log "G release sweep start"
hpgR large rlonly 42 $M5700 $O/allrl/t10_z0.326_s42.pt
hpgR large hybrid 42 $M9200 $O/hyb/t10_z0.326_s42.pt V2_V1FIRST=1
log "G check (10 deg / 0.326 through the wrapper, seed 42): all-RL $(seated $O/allrl/t10_z0.326_s42.pt) % (existing $(seated experiments/hybrid_ft/e2e/rlonly_s42.pt) %), hybrid $(seated $O/hyb/t10_z0.326_s42.pt) % (existing $(seated experiments/hybrid_v2/e2e/v1f_s42.pt) %)"
for TZ in "15 0.326" "20 0.326" "10 0.318" "15 0.318" "20 0.318"; do
  read T Z <<< "$TZ"
  for s in 42 7 123 1001 2002; do hpgR large rlonly $s $M5700 $O/allrl/t${T}_z${Z}_s$s.pt REL_TILT=$T REL_ZMIN=$Z; done
  for s in 42 7 123 1001 2002; do hpgR large hybrid $s $M9200 $O/hyb/t${T}_z${Z}_s$s.pt V2_V1FIRST=1 REL_TILT=$T REL_ZMIN=$Z; done
  log "G tilt $T / z $Z: all-RL $(mean5 $O/allrl/t${T}_z${Z} 2>/dev/null) %, hybrid $(mean5 $O/hyb/t${T}_z${Z} 2>/dev/null) %"
done
python3 experiments/day_1206/report_g.py >> $NL 2>&1
log "STAGE G DONE"
