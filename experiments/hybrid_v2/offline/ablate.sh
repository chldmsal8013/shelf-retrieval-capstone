#!/bin/bash
# offline (cuRobo only, no sim): v2 planner on the 748 recorded large lift states (seeds 42/7/123), full and with each change off
cd ~/shelf_retrieval; O=experiments/hybrid_v2/offline; export PYTHONPATH=~/curobo_pydeps
run() { local tag=$1; shift; [ -f $O/$tag.json ] && return; env "$@" python -u scripts/curobo/hybrid_plan_v2.py --states experiments/curobo_hybrid/record/lift_all.pt --out $O/$tag > $O/$tag.log 2>&1; }
run full V2_FLOOR=1
run no_floor V2_FLOOR=0
run no_yaw V2_YAW=0
run no_esc V2_ESC=0
echo ABLATE DONE >> $O/ablate.done
