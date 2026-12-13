"""12-04 three-gear demo: cuRobo planner v2 (scripts/curobo/hybrid_plan_v2.py, unchanged, imported) with the other gears as obstacles.

Same server protocol as hybrid_plan_v2.py --serve, but each request item may carry "obs": a list of up to NOBS axis-aligned boxes
(lo xyz, hi xyz; env frame = cuRobo frame) for the gears that are not being carried (still on the shelf-1 floor, already on the base,
or lying elsewhere). The scene keeps a fixed number of cuboids: NOBS extra slots exist from the start, parked far away, and are moved
to the request's boxes before planning (cuRobo's collision cache then never changes size; the planner's own box clearance check reads
the same list). If the world update fails, the plan is made without the extra boxes and the result says so (obs_ok False).
HYB_GEAR / V2_* variables as hybrid_plan_v2.py."""
import os, sys, json, time
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/curobo"))
import numpy as np, torch
import hybrid_plan_v2 as V  # noqa: E402  (sets the gear-specific globals of hybrid_plan)
from curobo._src.geom.types import SceneCfg  # noqa: E402
B = V.B
NOBS = 2
FAR = ([5.0, 5.0, -5.0], [5.01, 5.01, -4.99])
BASE_BOXES = {k: [list(v[0]), list(v[1])] for k, v in B.BOXES.items()}


def boxes_with(extra):
    bx = dict(BASE_BOXES)
    for k in range(NOBS):
        lo, hi = extra[k] if k < len(extra) else FAR
        bx[f"seq_gear_{k}"] = [[float(x) for x in lo], [float(x) for x in hi]]
    return bx


def apply(bx):  # module globals read by HybridPlanner.clearance / rank at call time; FLOOR_I stays valid (extra boxes are appended)
    B.BOXES = bx; B.BN = list(bx)
    B.BLO = torch.tensor([v[0] for v in bx.values()], device=B.dev); B.BHI = torch.tensor([v[1] for v in bx.values()], device=B.dev)
    B.SCENE = {"cuboid": {n: {"dims": [h - l for l, h in zip(lo, hi)], "pose": [(l + h) / 2 for l, h in zip(lo, hi)] + [1, 0, 0, 0]} for n, (lo, hi) in bx.items()}}


apply(boxes_with([]))  # before the planner is built: its scene has the NOBS parked slots


class PlannerObs(V.HybridPlannerV2):
    def plan_obs(self, q0, ge, obs):
        obs = list(obs or [])[:NOBS]; ok, err = True, None
        try:
            apply(boxes_with(obs)); self.main.update_world(SceneCfg.create(B.SCENE))
        except Exception as ex:  # plan without the extra boxes
            ok, err = False, repr(ex)[:200]
            try:
                apply(boxes_with([])); self.main.update_world(SceneCfg.create(B.SCENE))
            except Exception:
                pass
        r = self.plan(q0, ge); r.update(n_obs=len(obs), obs_ok=ok)
        if err: r["obs_err"] = err
        return r


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--serve", type=int, required=True); ap.add_argument("--no_diag", action="store_true")
    a = ap.parse_args(); torch.manual_seed(0)
    hp = PlannerObs(diag=not a.no_diag)
    print(f"SEQ3 obstacle planner: {NOBS} gear slots, scene boxes {len(B.BN)}", flush=True)
    from multiprocessing.connection import Listener
    ls = Listener(("localhost", a.serve), authkey=b"hybrid"); print("SERVING", a.serve, flush=True)
    conn = ls.accept(); print("client connected", flush=True)
    while True:
        try: req = conn.recv()
        except EOFError: break
        if req == "bye": break
        conn.send([hp.plan_obs(r["q"], (np.asarray(r["ge_pos"]), np.asarray(r["ge_quat"])), r.get("obs")) for r in req])
    print("server done", flush=True); os._exit(0)
