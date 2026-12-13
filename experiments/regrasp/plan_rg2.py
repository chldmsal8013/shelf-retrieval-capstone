"""12-10 regrasp v2 planning server: scripts/curobo/hybrid_plan_v2.py unchanged (imported), plus one request kind for the regrasp:
{"kind": "pose", q, P (K,3), Q (K,4), ge_pos, ge_quat} -> cuRobo IK to any of the K EE goal poses (goalset; seeds near the start
joints) and plan_cspace from q, with the given attachment (an empty hand passes a dummy gear inside the closed fingers). Other
requests go to HybridPlannerV2.plan as before. Run as: plan_rg2.py --serve PORT (env as hybrid_plan_v2.py)."""
import os, sys, time, math
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/curobo"))
import numpy as np, torch
import hybrid_plan_v2 as V2  # noqa: E402
from hybrid_plan_v2 import HybridPlannerV2, B, dev  # noqa: E402
from curobo.types import GoalToolPose  # noqa: E402
from curobo._src.types.pose import Pose  # noqa: E402

class PlannerRG2(HybridPlannerV2):
    def plan_pose(self, q0, P, Q, ge):
        t0 = time.time(); q0 = np.asarray(q0, dtype=np.float32); out = dict(ok=False, reason=None, kind="pose")
        P = np.asarray(P, np.float32); Q = np.asarray(Q, np.float32); K = len(P)
        if K < self.n_goal: P = np.concatenate([P, P[-1:].repeat(self.n_goal - K, 0)]); Q = np.concatenate([Q, Q[-1:].repeat(self.n_goal - K, 0)])
        self.attach(self.main, q0, ge)
        g = GoalToolPose.from_poses({"ee_point": Pose(position=torch.tensor(P, device=dev), quaternion=torch.tensor(Q, device=dev))}, num_goalset=self.n_goal)
        ns = self.main.ik_solver.config.num_seeds
        sig = torch.where(torch.arange(ns, device=dev) < ns // 2, 0.1, 0.8).view(1, ns, 1)
        seed = torch.tensor(q0, device=dev).view(1, 1, 6) + sig * torch.randn(1, ns, 6, device=dev)
        r = self.main.ik_solver.solve_pose(g, return_seeds=8, current_state=self.js(self.main, q0), seed_config=seed)
        ok = r.success.view(-1); S = r.solution.view(-1, 6)[ok].cpu(); out["n_ik"] = int(len(S))
        if len(S) == 0: out.update(reason="IK (pose goal)", plan_s=time.time() - t0); return out
        order = (S - torch.tensor(q0)).abs().sum(1).argsort()
        res = None
        for i in order[:8].tolist():  # 12-10: more IK solutions and attempts (trajopt failures in the 16-env debug)
            rr = self.main.plan_cspace(self.js(self.main, S[i].numpy()), self.js(self.main, q0), max_attempts=4)
            if rr is not None and bool(rr.success.any()): res = rr; out["goal_q"] = S[i].tolist(); break
        if res is None: out.update(reason="path (trajopt, pose goal)", plan_s=time.time() - t0); return out
        ip = res.get_interpolated_plan(); last = int(res.interpolated_last_tstep.view(-1)[0]) if hasattr(res, "interpolated_last_tstep") else ip.position.shape[-2] - 1
        Pq = ip.position.view(-1, 6)[: last + 1].cpu().numpy()
        out.update(ok=True, traj=Pq.astype(np.float32), steps=len(Pq), plan_s=time.time() - t0); return out

if __name__ == "__main__":
    import argparse
    from multiprocessing.connection import Listener
    ap = argparse.ArgumentParser(); ap.add_argument("--serve", type=int, default=0); ap.add_argument("--no_diag", action="store_true")
    a = ap.parse_args(); torch.manual_seed(0); hp = PlannerRG2(diag=not a.no_diag)
    ls = Listener(("localhost", a.serve), authkey=b"hybrid"); print("SERVING", a.serve, flush=True)
    conn = ls.accept(); print("client connected", flush=True)
    while True:
        try: req = conn.recv()
        except EOFError: break
        if req == "bye": break
        res = []
        for r in req:
            ge = (np.asarray(r["ge_pos"]), np.asarray(r["ge_quat"]))
            if r.get("kind") == "pose":
                o = hp.plan_pose(r["q"], r["P"], r["Q"], ge); print("POSE", o.get("ok"), o.get("reason"), o.get("n_ik"), round(o.get("plan_s", 0), 2), flush=True); res.append(o)
            else: res.append(hp.plan(r["q"], ge))
        conn.send(res)
    print("server done", flush=True); os._exit(0)
