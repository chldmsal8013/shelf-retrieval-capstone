"""12-10 offline (no sim): can the v2 upright planner reach the axle with a top-down grasp (gear 40 mm along EE z, gear axis = -EE z),
or one tilted by 10 / 20 / 30 deg? Start joints from FI_hybrid bridge records."""
import os, sys, math, glob, torch, numpy as np
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/curobo"))
os.environ.setdefault("HYB_GEAR", "small")
import hybrid_plan_v2 as V2
hp = V2.HybridPlannerV2(diag=True)
d = torch.load(sorted(glob.glob(os.path.expanduser("~/shelf_retrieval/experiments/day_1208/FI_hybrid/record/rec_s9001.pt")))[0], weights_only=False)
rec = torch.load(os.path.expanduser("~/shelf_retrieval/experiments/day_1208/R_small/record/handoff_train.pt"), weights_only=False)
Q0 = rec["q"][:6, :6].numpy()  # carry hand-off joints (shelf 1)
for tilt in (0, 10, 20, 30, 45):
    a = math.radians(tilt); ok = 0; why = []
    # gear axis in the EE frame tilted by `tilt` about EE x from -z; gear root 40 mm along EE z
    gq = np.array([math.cos((math.pi - a) / 2), math.sin((math.pi - a) / 2), 0, 0])  # rotation about x by (pi - a): gear z -> -EE z tilted
    for q0 in Q0:
        r = hp.plan(q0, (np.array([-0.003, 0, 0.040]), gq)); ok += bool(r["ok"]); why.append(r.get("reason"))
    print(f"grasp tilt {tilt}: ok {ok}/{len(Q0)} reasons {why}", flush=True)
