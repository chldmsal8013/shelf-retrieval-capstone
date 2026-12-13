#!/bin/bash
# stage 1 (user item 1): large hybrid with planner v2 (no training): model_8800 -> cuRobo v2 -> model_9200, 5 seeds, vs v1 (52.3 %) and all-RL.
# + grip probes / closed-gripper cuRobo robots for medium and small (needed by stages 2 / 3; 1-env sims, serial).
source ~/shelf_retrieval/experiments/day_1203/lib3.sh
R=experiments/hybrid_v2; mkdir -p $R/e2e
for s in 42 7 123 1001 2002; do hpg large hybrid $s $M9200 $R/e2e/v2_s$s.pt; done
log "1 large v2 5 seeds: $(seated $R/e2e/v2_s{42,7,123,1001,2002}.pt) % (v1 52.27 %)"
python3 experiments/hybrid_gears/compare.py --title "large: hybrid planner v2 vs v1 (same insertion model_9200) vs all-RL" \
  --row "hybrid v2 + model_9200=$R/e2e/v2" --row "hybrid v1 + model_9200=experiments/hybrid_ft/e2e/ft9200" --row "all-RL (V3)=experiments/hybrid_ft/e2e/rlonly" \
  --json $R/compare.json > $R/compare.md 2> $R/compare.err
log "1 large comparison -> $R/compare.md"
for g in medium small; do
  [ -f scripts/curobo/out/ur5_robotiq_2f85_closed_$g.yml ] && continue
  GRIP_GEAR=$g timeout 900 python -u scripts/curobo/grip_probe.py > scripts/curobo/out_grip_probe_$g.log 2>&1
  GRIP_GEAR=$g PYTHONPATH=~/curobo_pydeps timeout 3600 python -u scripts/curobo/build_closed.py > scripts/curobo/out_build_closed_$g.log 2>&1
  log "1 closed-gripper robot $g: $(grep -h '^GRIP' scripts/curobo/out_grip_probe_$g.log | python3 -c "
import sys, json
s = sys.stdin.read().strip()
d = json.loads(s[5:]) if s else {}
print('finger', round(d.get('finger_joints', {}).get('finger_joint', -1), 3), 'held', d.get('held'), 'in-hand', round(d.get('inhand_deg', -1), 1))") | $(tail -1 scripts/curobo/out_build_closed_$g.log | cut -c1-80)"
done
log "STAGE 1 DONE"
