#!/bin/bash
# 12-05: rewrite experiments/2026-12-05_three_gears.md (new rule) from K (large -> medium -> small) and K2 (medium -> large -> small).
# usage: report_all.sh "<K status>" "<K seeds a,b>" "<K2 status>" "<K2 seeds>" ; run from ~/shelf_retrieval with the venv active
python3 experiments/three_gears/seq3_report2.py --out experiments/2026-12-05_three_gears.md \
  --run "K::experiments/day_1206/K/runs::large,medium,small::$2::$1" \
  --run "K2::experiments/day_1206/K2/runs::medium,large,small::$4::$3" \
  --note "$(cat experiments/three_gears/notes_1205.txt)"
