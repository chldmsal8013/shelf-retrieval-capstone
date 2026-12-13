"""12-03 cuRobo hybrid planner v2 (user request 12-02 22:50, item 1). hybrid_plan.py is unchanged and still the default of
hybrid_pipe.py; this file is used when HYB_PLANNER=v2. Same interface (HybridPlanner.plan(q0, ge) -> dict, --serve / --states).

Changes vs hybrid_plan.py (each can be switched off for the ablation, env vars):
  V2_FLOOR=1   goal clearance from the shelf-2 floor: every robot sphere at the goal joints >= FLOOR_MIN (20 mm) from the
               shelf2b_floor box (top and front face; cuRobo sphere model); solutions >= FLOOR_PREF (30 mm) are preferred.
  V2_YAW=1     gear-yaw candidates: IK is solved with seeds near the insertion policy's training starts AND wide / uniform seeds,
               all returned solutions are kept (each one ends with the gear upright at the goal, at some yaw about its axis),
               deduplicated per 15 deg yaw bin; collision-free ones (cuRobo scene check + the floor margin) are ranked
               (floor >= FLOOR_PREF first, then closeness to the policy's training-start median) and the path is tried to the
               best V2_K (4) of them in turn.
  V2_ESC=1     start escape: if the start is inside a box or closer than ESC_MARGIN (15 mm; v1: only when inside, to 3 mm),
               a short escape segment (finite-difference gradient on the sphere penetration, cosine profile, <= 0.5 rad/s) is
               planned first to a state >= ESC_MARGIN clear and the cuRobo path starts there; if trajopt still fails from that
               state, the escape is retried once to 2 x ESC_MARGIN.
Gear (HYB_GEAR = large | medium | small, default large):
  spheres      2 layers (z 11 / 24 mm above the gear root, as v1) x (centre + 10 rim spheres) sized to the gear tip radius
               (large 31, medium 21, small 11 mm);
  robot        out/ur5_robotiq_2f85_closed_<gear>.yml if present (build_closed.py GRIP_GEAR=<gear>, fingers closed on that gear),
               else the large-closed robot;
  base         the 3-axle base box shifted so that gear's axle is at (0, 0.62) (as pipe_reorient.py BASE3AX_AXLE);
  goal         gear root (0, 0.62, 0.479) upright (the median of the gear insertion policy's on-target training starts is
               0.479 for large and medium);
  IK seeds / selection reference: that gear insertion policy's training starts (large: insert_bridge/record/train.pt as v1;
               medium / small: gear_<g>/record/switch_train.pt).
Extra result fields: n_ik (solutions), n_yaw (distinct yaw bins collision-free), floor_mm (chosen goal), cand_tried, escape_margin.
V2_V1FIRST=1 (12-03, default off): v1's own goal choice (v1 IK seeding + nearest to the reference median) is tried first if it is
               collision-free and >= FLOOR_MIN from the floor; the v2 yaw candidates follow as fallbacks. Reason: the large insertion
               model_9200 was fine-tuned on v1 goals; when v2 picked another goal for the same start, insertion fell 76 -> 62 %.
New failure reason: 'goal floor margin' (collision-free IK solutions exist but none >= FLOOR_MIN from the shelf-2 floor)."""
import os, sys, math, time, json, argparse
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import hybrid_plan as B  # noqa: E402  (stubs viser, imports cuRobo)
from hybrid_plan import compose, inv, tilt_of, ge_from_record, dev  # noqa: E402

GEAR = os.environ.get("HYB_GEAR", "large"); assert GEAR in ("large", "medium", "small")
F_FLOOR = os.environ.get("V2_FLOOR", "1") == "1"; F_YAW = os.environ.get("V2_YAW", "1") == "1"; F_ESC = os.environ.get("V2_ESC", "1") == "1"
FLOOR_MIN, FLOOR_PREF = float(os.environ.get("V2_FLOOR_MIN", "0.02")), float(os.environ.get("V2_FLOOR_PREF", "0.03"))
V1FIRST = os.environ.get("V2_V1FIRST", "0") == "1"
K_CAND = int(os.environ.get("V2_K", "4")); ESC_MARGIN = float(os.environ.get("V2_ESC_M", "0.015"))
TIP_R = {"large": 0.031, "medium": 0.021, "small": 0.011}[GEAR]
AXLE_X = {"large": -0.0555, "medium": 0.0, "small": 0.0355}[GEAR]  # joint_pos_env_cfg.PLACE_3AX_AXLE_XY
REF = {"large": "insert_bridge/record/train.pt", "medium": "gear_medium/record/switch_train.pt", "small": "gear_small/record/switch_train.pt"}[GEAR]

# --- gear-specific module globals of hybrid_plan (its methods read them at call time) ---
import json as _j
_bx = {k: [list(v[0]), list(v[1])] for k, v in _j.load(open(os.path.join(B.EXP, "curobo_prep/plan_check.json")))["scene_boxes"].items()}
_bx["gear_base_3axle"][0][0] -= AXLE_X; _bx["gear_base_3axle"][1][0] -= AXLE_X
B.BOXES = _bx
B.SCENE = {"cuboid": {n: {"dims": [h - l for l, h in zip(lo, hi)], "pose": [(l + h) / 2 for l, h in zip(lo, hi)] + [1, 0, 0, 0]} for n, (lo, hi) in _bx.items()}}
B.BN = list(_bx); B.BLO = torch.tensor([v[0] for v in _bx.values()], device=dev); B.BHI = torch.tensor([v[1] for v in _bx.values()], device=dev)
_rc, _rs = TIP_R - 0.0095 * TIP_R / 0.031 - 0.001, 0.0105 * TIP_R / 0.031 + 0.001  # rim sphere centre radius / sphere radius (large: 21.5 / 10.5 mm)
if GEAR == "large": _rc, _rs = 0.0215, 0.0105
_sp = []
for z in (0.011, 0.024):
    _sp.append([0, 0, z, min(0.012, TIP_R)])
    for i in range(10): _sp.append([_rc * math.cos(2 * math.pi * i / 10), _rc * math.sin(2 * math.pi * i / 10), z, _rs])
B.SPT = torch.tensor(_sp, device=dev, dtype=torch.float32); B.NSP = len(_sp)
_ref = torch.load(os.path.join(B.EXP, REF), weights_only=False)
B.BR = _ref["q"][:, :6].float(); B.Q_MED = B.BR.median(0).values
_closed = os.path.join(B.OUT, f"ur5_robotiq_2f85_closed_{GEAR}")
ROBOT = _closed if os.path.exists(_closed + ".yml") else os.path.join(B.OUT, "ur5_robotiq_2f85_closed_large")
_HO = os.path.join(B.HO, f"v2_{GEAR}"); os.makedirs(_HO, exist_ok=True)


def robot_files():
    """closed-gripper URDF / yml (this gear's if built) with the arm limits narrowed to the carry env's action clip (as v1)"""
    import re, yaml
    u = open(ROBOT + ".urdf").read()
    for j, lo, hi in (("shoulder_pan_joint", B.PAN0 - B.PANR, B.PAN0 + B.PANR), ("shoulder_lift_joint", B.LIFT_MIN, 2 * math.pi)):
        u, n = re.subn(r'(<joint name="%s" type="revolute">.*?<limit lower=")[^"]*(" upper=")[^"]*(")' % j, r"\g<1>%.4f\g<2>%.4f\g<3>" % (lo, hi), u)
        assert n == 1, j
    urdf = os.path.join(_HO, "ur5_closed_clip.urdf"); open(urdf, "w").write(u)
    y = yaml.safe_load(open(ROBOT + ".yml")); y["kinematics"]["urdf_path"] = urdf
    yml = os.path.join(_HO, "ur5_closed_clip.yml"); yaml.safe_dump(y, open(yml, "w"), sort_keys=False)
    return yml, ROBOT + ".yml"
B.robot_files = robot_files
FLOOR_I = B.BN.index("shelf2b_floor")


class HybridPlannerV2(B.HybridPlanner):
    def __init__(self, **kw):
        super().__init__(**kw)
        print(f"V2 gear {GEAR} robot {os.path.basename(ROBOT)} | floor {F_FLOOR} ({FLOOR_MIN * 1e3:.0f} / {FLOOR_PREF * 1e3:.0f} mm) | yaw {F_YAW} (K {K_CAND}) "
              f"| escape {F_ESC} ({ESC_MARGIN * 1e3:.0f} mm) | ref {REF} | spheres {B.NSP} | v1-first {V1FIRST}", flush=True)

    def ik_all(self, pl, g, q0):
        """IK solutions from 3 seed sets (near the reference starts, wide around them, uniform in the clipped joint box)"""
        ns = pl.ik_solver.config.num_seeds; out = []
        lo, hi = B.LIM_CLIP[0].clone(), B.LIM_CLIP[1].clone(); lo[2:], hi[2:] = -math.pi, math.pi; lo[5], hi[5] = B.Q_MED[5] - math.pi, B.Q_MED[5] + math.pi
        sets = [("near", 0.05), ("wide", 0.5), ("uniform", None)] if F_YAW else [("v1", -1)]
        for name, sig in sets:
            if sig == -1:  # v1 seeding
                idx = torch.randint(0, len(B.BR), (ns,)); s_ = torch.where(torch.arange(ns, device=dev) < ns // 2, 0.05, 0.5).view(1, ns, 1)
                seed = B.BR[idx].to(dev).view(1, ns, 6) + s_ * torch.randn(1, ns, 6, device=dev)
            elif sig is None:
                seed = (lo + (hi - lo) * torch.rand(ns, 6)).to(dev).view(1, ns, 6)
            else:
                idx = torch.randint(0, len(B.BR), (ns,)); seed = B.BR[idx].to(dev).view(1, ns, 6) + sig * torch.randn(1, ns, 6, device=dev)
            r = pl.ik_solver.solve_pose(g, return_seeds=ns if F_YAW else 8, current_state=self.js(pl, q0), seed_config=seed)
            ok = r.success.view(-1); out.append(r.solution.view(-1, 6)[ok].cpu())
        return torch.cat(out)

    def rank(self, S, ge):
        """-> candidates (list of (q, floor_mm, yaw_bin)) best first, n_yaw, reason if none"""
        S = S.clone(); k = torch.round((B.Q_MED[5] - S[:, 5]) / (2 * math.pi)); w = S[:, 5] + 2 * math.pi * k
        S[:, 5] = torch.where(w.abs() <= 2 * math.pi, w, S[:, 5])
        dr, dg = self.clearance(self.main, S.numpy()); floor = dr[:, FLOOR_I].cpu(); free = (torch.minimum(dr.min(1).values, dg.min(1).values) >= 0).cpu()
        pe, qe = self.ee(self.main, S.numpy()); yb = []
        for i in range(len(S)):
            _, gq = compose(pe[i].cpu().numpy(), qe[i].cpu().numpy(), *ge); yb.append(int(round(math.degrees(2 * math.atan2(gq[3], gq[0])) / 15.0)) % 24)
        yb = torch.tensor(yb); dist = (S - B.Q_MED).abs().sum(1)
        ok = free & (floor >= FLOOR_MIN) if F_FLOOR else free
        n_yaw = len(set(yb[free].tolist()))
        if not bool(ok.any()): return [], n_yaw, ("goal floor margin" if bool(free.any()) else "goal collision (sphere check)")
        pref = (floor >= FLOOR_PREF) if F_FLOOR else torch.ones_like(ok)
        key = dist + 100.0 * (~pref).float() + 1e6 * (~ok).float()
        order = torch.argsort(key); cands, seen = [], set()
        for i in order.tolist():
            if not bool(ok[i]): break
            if F_YAW and int(yb[i]) in seen: continue
            seen.add(int(yb[i])); cands.append((S[i], float(floor[i]) * 1e3, int(yb[i])))
            if len(cands) >= (K_CAND if F_YAW else 1): break
        return cands, n_yaw, None

    def v1_first(self, cands, g, q_in, ge):
        """V2_V1FIRST: put v1's goal (hybrid_plan.HybridPlanner.ik + select) first if it passes the v2 checks"""
        if not V1FIRST: return cands
        S1 = self.ik(self.main, g, q_in)
        if len(S1) == 0: return cands
        q1, _ = self.select(S1); c1, _, _ = self.rank(q1.view(1, 6), ge)
        return (c1[:1] + [c for c in cands if c[2] != c1[0][2]])[:K_CAND + 1] if c1 else cands

    def esc_seg(self, q0, margin):
        qf, nit = self.escape(q0, margin=margin, iters=60)
        if qf is None: return None, nit, 0.0
        n = max(8, int(math.ceil(1.571 * float(np.abs(qf - q0).max()) / (B.ESC_V * self.dt))))
        u = (1 - np.cos(np.pi * np.arange(1, n + 1, dtype=np.float32) / n)) / 2
        E = (q0[None] + (qf - q0)[None] * u[:, None]).astype(np.float32)
        pa, _ = self.ee(self.main, np.stack([q0, qf.astype(np.float32)])); return E, nit, float((pa[1] - pa[0]).norm()) * 1e3

    def plan(self, q0, ge):
        t0 = time.time(); q0 = np.asarray(q0, dtype=np.float32); out = dict(ok=False, reason=None, planner="v2", gear=GEAR)
        if ((torch.tensor(q0) < B.LIM_CLIP[0]) | (torch.tensor(q0) > B.LIM_CLIP[1])).any():
            out.update(reason="joint range (start)", plan_s=time.time() - t0); return out
        self.attach(self.main, q0, ge); g = self.goal(ge)
        _pe, _qe = self.ee(self.main, q0); out.update(start_ee_pos=_pe[0].cpu().numpy(), start_ee_quat=_qe[0].cpu().numpy())
        dr0, dg0 = self.clearance(self.main, q0); sc = float(torch.minimum(dr0, dg0).min()); out["start_clear_mm"] = round(sc * 1e3, 1)
        esc_m = ESC_MARGIN if F_ESC else 0.003; need = (sc < esc_m) if F_ESC else (sc < 0)
        Esc = np.zeros((0, 6), np.float32); q_in = q0
        if need:
            Esc, nit, mm = self.esc_seg(q0, esc_m); out["escape_iters"] = nit
            if Esc is None:
                out.update(reason="start collision", plan_s=time.time() - t0); return out
            q_in = Esc[-1]; out.update(escape_mm=round(mm, 1), escape_steps=len(Esc), escape_margin=esc_m)
        S = self.ik_all(self.main, g, q_in); out["n_ik"] = int(len(S))
        if len(S) == 0:
            reason = "IK impossible"
            if self.diag:
                self.attach(self.nw_clip, q0, ge); Sn = self.ik(self.nw_clip, g, q0)
                if len(Sn):
                    reason = "goal collision"; qn, _ = self.select(Sn); dr, dg = self.clearance(self.main, qn.numpy())
                    out["goal_coll"] = ("robot-" + B.BN[int(dr[0].argmin())]) if float(dr.min()) < float(dg.min()) else ("gear-" + B.BN[int(dg[0].argmin())])
                else:
                    self.attach(self.nw_orig, q0, ge)
                    if len(self.ik(self.nw_orig, g, q0)): reason = "joint range (goal)"
            out.update(reason=reason, plan_s=time.time() - t0); return out
        cands, n_yaw, why = self.rank(S, ge); out["n_yaw"] = n_yaw; cands = self.v1_first(cands, g, q_in, ge)
        if not cands:
            out.update(reason=why, plan_s=time.time() - t0); return out
        res = None; tried = 0
        for retry in range(2 if F_ESC else 1):
            for qg, fl, yb in cands:
                tried += 1; r = self.main.plan_cspace(self.js(self.main, qg.numpy()), self.js(self.main, q_in), max_attempts=2 if F_YAW else 3)
                if r is not None and bool(r.success.any()):
                    res = r; out.update(goal_q=qg.tolist(), floor_mm=round(fl, 1), goal_yaw_bin=yb); break
            if res is not None or not F_ESC: break
            E2, nit, mm = self.esc_seg(q0, 2 * esc_m)  # retry from further out
            if E2 is None: break
            Esc, q_in = E2, E2[-1]; out.update(escape_mm=round(mm, 1), escape_steps=len(Esc), escape_margin=2 * esc_m, escape_retry=True)
            S = self.ik_all(self.main, g, q_in); cands, _, _ = self.rank(S, ge) if len(S) else ([], 0, None); cands = self.v1_first(cands, g, q_in, ge)
        out["cand_tried"] = tried
        if res is None:
            out.update(reason="path (trajopt)", plan_s=time.time() - t0); return out
        qg = torch.tensor(out["goal_q"]); out["goal_in_core"] = bool(((qg >= B.RO_Q_LO - B.CORE_M) & (qg <= B.RO_Q_HI + B.CORE_M)).all())
        ip = res.get_interpolated_plan(); last = int(res.interpolated_last_tstep.view(-1)[0]) if hasattr(res, "interpolated_last_tstep") else ip.position.shape[-2] - 1
        P = np.concatenate([Esc, ip.position.view(-1, 6)[: last + 1].cpu().numpy()]); out["plan_s"] = time.time() - t0
        pe, _ = self.ee(self.main, P); pe = pe.cpu().numpy(); dt = self.dt
        jerk = np.diff(P, n=3, axis=0) / dt ** 3 if len(P) > 3 else np.zeros((1, 6))
        dr, dg = self.clearance(self.main, P[len(Esc):]); rb, gb = dr.min(0).values, dg.min(0).values
        pe_end, qe_end = self.ee(self.main, P[-1]); gp, gq = compose(pe_end[0].cpu().numpy(), qe_end[0].cpu().numpy(), *ge)
        out.update(ok=True, traj=P.astype(np.float32), steps=len(P), duration_s=round(len(P) * dt, 3), joint_path_rad=float(np.abs(np.diff(P, axis=0)).sum()),
                   ee_path_m=float(np.linalg.norm(np.diff(pe, axis=0), axis=1).sum()), jerk_max=float(np.abs(jerk).max()), jerk_rms=float(np.sqrt((jerk ** 2).mean())),
                   robot_min_clear_mm=round(float(rb.min()) * 1e3, 1), robot_min_box=B.BN[int(rb.argmin())], gear_min_clear_mm=round(float(gb.min()) * 1e3, 1),
                   gear_min_box=B.BN[int(gb.argmin())], end_gear_xy_mm=round(float(np.linalg.norm(gp[:2] - np.array(B.GOAL_G[:2]))) * 1e3, 2),
                   end_gear_z=round(float(gp[2]), 4), end_gear_tilt=round(tilt_of(gq), 2))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--states", default=None); ap.add_argument("--serve", type=int, default=0)
    ap.add_argument("--out", default=None); ap.add_argument("--max", type=int, default=100000); ap.add_argument("--no_diag", action="store_true")
    ap.add_argument("--idx", default=None, help="comma list of state indices (offline)")
    a = ap.parse_args(); torch.manual_seed(0)
    hp = HybridPlannerV2(diag=not a.no_diag)
    if a.serve:
        from multiprocessing.connection import Listener
        ls = Listener(("localhost", a.serve), authkey=b"hybrid"); print("SERVING", a.serve, flush=True)
        conn = ls.accept(); print("client connected", flush=True)
        while True:
            try: req = conn.recv()
            except EOFError: break
            if req == "bye": break
            conn.send([hp.plan(r["q"], (np.asarray(r["ge_pos"]), np.asarray(r["ge_quat"]))) for r in req])
        print("server done", flush=True); os._exit(0)
    d = torch.load(a.states, weights_only=False); n = min(a.max, len(d["q"]))
    I = [int(x) for x in a.idx.split(",")] if a.idx else list(range(n))
    rows = []; t0 = time.time()
    for k, i in enumerate(I):
        r = hp.plan(d["q"][i, :6].numpy(), ge_from_record(d, i)); r["inhand"] = float(d["inhand"][i]); r["src"] = i
        for x in ("traj", "start_ee_pos", "start_ee_quat"): r.pop(x, None)
        rows.append(r)
        if k % 50 == 0: print(k, round(time.time() - t0), "s", r.get("reason") or "ok", flush=True)
    title = f"v2 {GEAR} floor {F_FLOOR} yaw {F_YAW} esc {F_ESC}: {os.path.basename(a.states)} (n {len(I)})"
    md = B.summarize(rows, title); print(md, flush=True)
    if a.out: json.dump(dict(rows=rows, title=title), open(a.out + ".json", "w")); open(a.out + ".md", "w").write(md + "\n")
