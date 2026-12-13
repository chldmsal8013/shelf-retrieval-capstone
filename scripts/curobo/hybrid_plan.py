"""12-02 cuRobo hybrid (large): carry [RL, model_8800, stopped when the gear is held and 5 cm off the floor] -> move + upright
[cuRobo, this file] -> insertion [RL, InsertFromBridge model_5700] -> release [auto rule].

Planning for one hand-off state (arm joints q, gear pose in the EE frame = the actual in-hand pose):
  goal   gear root at the centre of model_5700's start states (bridge-end median (0.0001, 0.6197, 0.4778) -> (0, 0.62, 0.479)),
         gear axis vertical, yaw about the axis free (24 candidates, every 15 deg, as one cuRobo goalset)
         -> EE goal = gear goal * (gear in EE)^-1
  IK     cuRobo IK (gear attached, scene, tightened joint limits), seeded with arm joints of model_5700's training starts
         (experiments/insert_bridge/record/train.pt); of the returned solutions, wrist 3 is moved to the 2*pi branch nearest the
         training starts and the solution closest to their median is taken (model_5700's arm frame is absolute: a goal on the other
         wrist-3 branch would make it spin the wrist by 2*pi)
  path   cuRobo plan_cspace start q -> IK goal, gear attached, closed-gripper robot (build_closed.py), interpolated at the env step
         (0.02 s)
Robot: out/ur5_robotiq_2f85_closed_large.yml with the URDF joint limits narrowed to the carry env's arm-action clip (shoulder pan
-0.146 +- 120 deg, shoulder lift >= -95 deg), since the trajectory is sent through that action term -> out/hybrid/.
Scene: experiments/curobo_prep/plan_check.json boxes, 3-axle base box moved +55.5 mm in x (large axle at (0, 0.62), as
Place-InsertFromBridge-Large-V0 / pipe_reorient BASE3AX=1).
Gear: the 22 spheres of plan_attached.py (USD size), attached at the actual in-hand pose.

Failure reasons, in this order: joint range (start) | IK: goal collision (IK found without the scene) / joint range (goal) (found
only with the URDF limits) / IK impossible | path: start collision (start spheres inside a box) / path (trajopt).
12-02 (real hand-offs): a start with spheres inside a box first gets an escape segment (HybridPlanner.escape, HYB_ESCAPE=1 default);
'start collision' then means the escape failed.

Modes (PYTHONPATH=~/curobo_pydeps):
  --proxy N          N proxy lift states (daytime dry run, no sim): grasp geometry (gear in EE) from N model_8800 hand-off records,
                     gripper pointing down at the reset yaw +- 30 deg, gear root at a spawn-window xy (x 0.72-0.78, y +-0.10), 5 cm up
  --states f.pt      recorded lift states (record_lift.py: q, ee, ee_quat, gear, gear_quat, inhand)
  --serve PORT       planning server for hybrid_pipe.py (multiprocessing.connection, localhost)"""
import sys, types, os, json, math, time, argparse, re
class _Stub(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return object
for m in ("viser", "viser.transforms", "viser.extras"): sys.modules[m] = _Stub(m)
import numpy as np, torch, yaml
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState
from curobo._src.types.pose import Pose

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out"); HO = os.path.join(OUT, "hybrid"); os.makedirs(HO, exist_ok=True)
EXP = os.path.expanduser("~/shelf_retrieval/experiments")
dev = torch.device("cuda")
BOXES = {k: [list(v[0]), list(v[1])] for k, v in json.load(open(os.path.join(EXP, "curobo_prep/plan_check.json")))["scene_boxes"].items()}
BOXES["gear_base_3axle"][0][0] += 0.0555; BOXES["gear_base_3axle"][1][0] += 0.0555  # large axle at (0, 0.62)
SCENE = {"cuboid": {n: {"dims": [h - l for l, h in zip(lo, hi)], "pose": [(l + h) / 2 for l, h in zip(lo, hi)] + [1, 0, 0, 0]} for n, (lo, hi) in BOXES.items()}}
SCENE_EMPTY = {"cuboid": {"far": {"dims": [0.01, 0.01, 0.01], "pose": [5.0, 5.0, -5.0, 1, 0, 0, 0]}}}
GOAL_G = (0.0, 0.62, 0.479)
BR = torch.load(os.path.join(EXP, "insert_bridge/record/train.pt"), weights_only=False)["q"][:, :6].float()
Q_MED = BR.median(0).values  # [1.429, -0.618, -0.564, -0.536, -1.676, 5.579]
RO_Q_LO = torch.tensor((1.125, -0.888, -1.478, -1.105, -2.703, 5.138)); RO_Q_HI = torch.tensor((1.707, -0.003, 0.002, -0.185, -0.819, 5.747))  # mdp/reorient.py
CORE_M = 0.3  # V3 margin
PAN0, PANR, LIFT_MIN = -0.146, math.radians(120.0), math.radians(-95.0)  # joint_pos_env_cfg.py PLACE_PAN_RESET / RANGE / LIFT_MIN
LIM_CLIP = torch.tensor([[PAN0 - PANR, LIFT_MIN, -math.pi, -2 * math.pi, -2 * math.pi, -2 * math.pi], [PAN0 + PANR, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi]])
ESCAPE = os.environ.get("HYB_ESCAPE", "1") == "1"; ESC_V = 0.5  # 12-02: start-collision escape (see HybridPlanner.escape), joint speed rad/s
SP = []
for z in (0.011, 0.024):  # plan_attached.py: 2 layers x (centre + 10 rim spheres), reach 32 mm, z 0.5..34.5 mm above the gear root
    SP.append([0, 0, z, 0.012])
    for i in range(10): SP.append([0.0215 * math.cos(2 * math.pi * i / 10), 0.0215 * math.sin(2 * math.pi * i / 10), z, 0.0105])
SPT = torch.tensor(SP, device=dev, dtype=torch.float32); NSP = len(SP)
BN = list(BOXES); BLO = torch.tensor([v[0] for v in BOXES.values()], device=dev); BHI = torch.tensor([v[1] for v in BOXES.values()], device=dev)


def robot_files():
    """closed-gripper URDF / yml with the arm limits narrowed to the carry env's action clip"""
    u = open(os.path.join(OUT, "ur5_robotiq_2f85_closed_large.urdf")).read()
    for j, lo, hi in (("shoulder_pan_joint", PAN0 - PANR, PAN0 + PANR), ("shoulder_lift_joint", LIFT_MIN, 2 * math.pi)):
        u, n = re.subn(r'(<joint name="%s" type="revolute">.*?<limit lower=")[^"]*(" upper=")[^"]*(")' % j, r"\g<1>%.4f\g<2>%.4f\g<3>" % (lo, hi), u)
        assert n == 1, j
    urdf = os.path.join(HO, "ur5_closed_large_clip.urdf"); open(urdf, "w").write(u)
    y = yaml.safe_load(open(os.path.join(OUT, "ur5_robotiq_2f85_closed_large.yml"))); y["kinematics"]["urdf_path"] = urdf
    yml = os.path.join(HO, "ur5_closed_large_clip.yml"); yaml.safe_dump(y, open(yml, "w"), sort_keys=False)
    return yml, os.path.join(OUT, "ur5_robotiq_2f85_closed_large.yml")


# quaternions (w, x, y, z), numpy
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
def qconj(a): return np.array([a[0], -a[1], -a[2], -a[3]])
def qrot(q, v): return qmul(qmul(q, np.r_[0.0, v]), qconj(q))[1:]
def rel(p_a, q_a, p_b, q_b):  # pose of b in frame a
    return qrot(qconj(q_a), np.asarray(p_b) - np.asarray(p_a)), qmul(qconj(q_a), q_b)
def compose(p_a, q_a, p_b, q_b): return np.asarray(p_a) + qrot(q_a, p_b), qmul(q_a, q_b)
def inv(p, q): qi = qconj(q); return -qrot(qi, p), qi
def tilt_of(q): return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (q[1] ** 2 + q[2] ** 2)))))


class HybridPlanner:
    def __init__(self, n_goal=24, dt=0.02, diag=True, pos_tol=0.002, rot_tol=0.02):
        yml_clip, yml_orig = robot_files(); t0 = time.time()
        mk = lambda yml, scene, ng: MotionPlanner(MotionPlannerCfg.create(robot=yml, scene_model=scene, max_goalset=ng, interpolation_dt=dt,
                                                                          position_tolerance=pos_tol, orientation_tolerance=rot_tol))
        self.main = mk(yml_clip, SCENE, n_goal); self.main.warmup(enable_graph=True, num_warmup_iterations=2)
        self.diag = diag
        if diag:
            self.nw_clip = mk(yml_clip, SCENE_EMPTY, n_goal); self.nw_clip.warmup(enable_graph=False, num_warmup_iterations=1)
            self.nw_orig = mk(yml_orig, SCENE_EMPTY, n_goal); self.nw_orig.warmup(enable_graph=False, num_warmup_iterations=1)
        self.n_goal, self.dt = n_goal, dt
        self.psi = [2 * math.pi * k / n_goal for k in range(n_goal)]
        self.att_idx = self.main.attachment_manager.kinematics_params.get_sphere_index_from_link_name("attached_object").tolist()[:NSP]
        print(f"HybridPlanner ready {time.time() - t0:.1f} s | goalset {n_goal} | dt {dt} | tol {pos_tol} m {rot_tol} | diag {diag}", flush=True)

    def js(self, pl, q): return JointState.from_position(torch.as_tensor(np.asarray(q, dtype=np.float32), device=dev).view(-1, 6), joint_names=pl.joint_names)
    def ee(self, pl, q):
        p = pl.compute_kinematics(self.js(pl, q)).tool_poses.get_link_pose("ee_point"); return p.position.view(-1, 3), p.quaternion.view(-1, 4)
    def attach(self, pl, q, ge):  # ge = (pos, quat) of the gear root in the EE frame
        pe, qe = self.ee(pl, q); gp, gq = compose(pe[0].cpu().numpy(), qe[0].cpu().numpy(), *ge)
        gw = Pose(position=torch.tensor([gp], device=dev, dtype=torch.float32), quaternion=torch.tensor([gq], device=dev, dtype=torch.float32))
        pl.attachment_manager.update(SPT, self.js(pl, q), link_name="attached_object", world_objects_pose_offset=gw)
    def goal(self, ge):  # EE goal poses for the gear upright at GOAL_G, one per yaw
        ip, iq = inv(*ge); P, Q = [], []
        for s in self.psi:
            p, q = compose(np.array(GOAL_G), np.array([math.cos(s / 2), 0, 0, math.sin(s / 2)]), ip, iq); P.append(p); Q.append(q)
        return GoalToolPose.from_poses({"ee_point": Pose(position=torch.tensor(np.array(P), device=dev, dtype=torch.float32),
                                                         quaternion=torch.tensor(np.array(Q), device=dev, dtype=torch.float32))}, num_goalset=self.n_goal)
    def ik(self, pl, g, q0):
        ns = pl.ik_solver.config.num_seeds; idx = torch.randint(0, len(BR), (ns,))
        sig = torch.where(torch.arange(ns, device=dev) < ns // 2, 0.05, 0.5).view(1, ns, 1)  # half near model_5700's starts, half wider
        seed = BR[idx].to(dev).view(1, ns, 6) + sig * torch.randn(1, ns, 6, device=dev)
        r = pl.ik_solver.solve_pose(g, return_seeds=8, current_state=self.js(pl, q0), seed_config=seed)
        ok = r.success.view(-1); return r.solution.view(-1, 6)[ok].cpu()
    def select(self, S):
        S = S.clone(); k = torch.round((Q_MED[5] - S[:, 5]) / (2 * math.pi)); w = S[:, 5] + 2 * math.pi * k
        S[:, 5] = torch.where(w.abs() <= 2 * math.pi, w, S[:, 5])
        i = int((S - Q_MED).abs().sum(1).argmin()); q = S[i]
        core = bool(((q >= RO_Q_LO - CORE_M) & (q <= RO_Q_HI + CORE_M)).all())
        return q, core
    def clearance(self, pl, Q):  # sphere surface to box signed distance (m), per state: min robot, min gear, and the closest box
        Q = torch.as_tensor(np.asarray(Q, dtype=np.float32)).view(-1, 6); outs = []
        for c in torch.split(Q, 64):
            S = pl.compute_kinematics(self.js(pl, c.numpy())).robot_spheres.view(len(c), -1, 4)
            cc = (BLO + BHI) / 2; hh = (BHI - BLO) / 2
            qd = (S[..., None, :3] - cc).abs() - hh; d = qd.clamp(min=0).norm(dim=-1) + qd.max(dim=-1).values.clamp(max=0) - S[..., 3:4]
            outs.append(torch.where(S[..., 3:4] > 0, d, torch.full_like(d, 9.0)))
        d = torch.cat(outs)  # (T, S, B)
        gm = torch.zeros(d.shape[1], dtype=torch.bool, device=dev); gm[self.att_idx] = True
        dr, dg = d[:, ~gm].min(1).values, d[:, gm].min(1).values  # (T, B)
        dr[:, BN.index("ground")] = 9.0  # the robot base stands on the ground slab (8 mm sphere gap, constant); ground counts for the gear only
        return dr, dg

    def escape(self, q0, margin=0.003, step=0.02, iters=40):
        """12-02: the real hand-off pose has the wrist / gripper / gear spheres up to ~15 mm inside the shelf-1 side wall (sphere
        model padding + model_8800 sweeping along the wall); cuRobo rejects a start in collision. Move the joints out by gradient
        steps on the penetration (finite differences, <= `step` rad per iteration) until every sphere is >= margin from every box.
        -> (q_free or None, iterations)"""
        q = torch.as_tensor(np.asarray(q0, dtype=np.float32)).clone(); E = torch.eye(6) * 1e-3
        pen = lambda dr, dg: (margin - dr).clamp(min=0).sum(1) + (margin - dg).clamp(min=0).sum(1)
        for it in range(iters):
            Q = torch.cat([q[None], q[None] + E]); dr, dg = self.clearance(self.main, Q.numpy()); f = pen(dr, dg).cpu()
            if f[0] <= 0: return q.numpy(), it
            g = (f[1:] - f[0]) / 1e-3
            if float(g.abs().max()) < 1e-9: return None, it
            q = q - step * g / g.abs().max(); q = torch.maximum(torch.minimum(q, LIM_CLIP[1]), LIM_CLIP[0])
        dr, dg = self.clearance(self.main, q.numpy())
        return (q.numpy(), iters) if float(pen(dr, dg)[0]) <= 0 else (None, iters)

    def plan(self, q0, ge):
        """q0: 6 arm joints at the hand-off; ge: (pos, quat) gear root in the EE frame. -> dict(ok, reason, traj, ...)"""
        t0 = time.time(); q0 = np.asarray(q0, dtype=np.float32); out = dict(ok=False, reason=None)
        if ((torch.tensor(q0) < LIM_CLIP[0]) | (torch.tensor(q0) > LIM_CLIP[1])).any():
            out.update(reason="joint range (start)", plan_s=time.time() - t0); return out
        self.attach(self.main, q0, ge); g = self.goal(ge)
        _pe, _qe = self.ee(self.main, q0); out.update(start_ee_pos=_pe[0].cpu().numpy(), start_ee_quat=_qe[0].cpu().numpy())
        dr0, dg0 = self.clearance(self.main, q0); out["start_clear_mm"] = round(float(torch.minimum(dr0, dg0).min()) * 1e3, 1)
        Esc = np.zeros((0, 6), np.float32); q_in = q0
        if ESCAPE and out["start_clear_mm"] < 0:  # escape segment: q0 -> q_free in a straight joint line at <= ESC_V rad/s
            qf, nit = self.escape(q0); out["escape_iters"] = nit
            if qf is None:
                out.update(reason="start collision", plan_s=time.time() - t0); return out
            n = max(8, int(math.ceil(1.571 * float(np.abs(qf - q0).max()) / (ESC_V * self.dt))))  # cosine profile, peak speed ESC_V
            u = (1 - np.cos(np.pi * np.arange(1, n + 1, dtype=np.float32) / n)) / 2
            Esc = (q0[None] + (qf - q0)[None] * u[:, None]).astype(np.float32); q_in = qf.astype(np.float32)
            pa, _ = self.ee(self.main, np.stack([q0, q_in])); out["escape_mm"] = round(float((pa[1] - pa[0]).norm()) * 1e3, 1); out["escape_steps"] = n
        S = self.ik(self.main, g, q_in)
        if len(S) == 0:
            reason = "IK impossible"
            if self.diag:
                self.attach(self.nw_clip, q0, ge); Sn = self.ik(self.nw_clip, g, q0)
                if len(Sn):
                    reason = "goal collision"; qn, _ = self.select(Sn); dr, dg = self.clearance(self.main, qn.numpy())
                    out["goal_coll"] = ("robot-" + BN[int(dr[0].argmin())]) if float(dr.min()) < float(dg.min()) else ("gear-" + BN[int(dg[0].argmin())])
                else:
                    self.attach(self.nw_orig, q0, ge)
                    if len(self.ik(self.nw_orig, g, q0)): reason = "joint range (goal)"
            out.update(reason=reason, plan_s=time.time() - t0); return out
        qg, core = self.select(S); out.update(goal_q=qg.tolist(), goal_in_core=core)
        res = self.main.plan_cspace(self.js(self.main, qg.numpy()), self.js(self.main, q_in), max_attempts=3)
        if res is None or not bool(res.success.any()):
            out.update(reason="start collision" if (out["start_clear_mm"] < 0 and not len(Esc)) else "path (trajopt)", plan_s=time.time() - t0); return out
        ip = res.get_interpolated_plan(); last = int(res.interpolated_last_tstep.view(-1)[0]) if hasattr(res, "interpolated_last_tstep") else ip.position.shape[-2] - 1
        P = np.concatenate([Esc, ip.position.view(-1, 6)[: last + 1].cpu().numpy()]); out["plan_s"] = time.time() - t0
        pe, _ = self.ee(self.main, P); pe = pe.cpu().numpy(); dt = self.dt
        jerk = np.diff(P, n=3, axis=0) / dt ** 3 if len(P) > 3 else np.zeros((1, 6))
        dr, dg = self.clearance(self.main, P[len(Esc):])  # planned part (the escape starts inside the padding by construction)
        rb, gb = dr.min(0).values, dg.min(0).values
        # gear pose at the end of the path (FK + in-hand pose) vs the goal
        pe_end, qe_end = self.ee(self.main, P[-1]); gp, gq = compose(pe_end[0].cpu().numpy(), qe_end[0].cpu().numpy(), *ge)
        out.update(ok=True, traj=P.astype(np.float32), steps=len(P), duration_s=round(len(P) * dt, 3), joint_path_rad=float(np.abs(np.diff(P, axis=0)).sum()),
                   ee_path_m=float(np.linalg.norm(np.diff(pe, axis=0), axis=1).sum()), jerk_max=float(np.abs(jerk).max()), jerk_rms=float(np.sqrt((jerk ** 2).mean())),
                   robot_min_clear_mm=round(float(rb.min()) * 1e3, 1), robot_min_box=BN[int(rb.argmin())], gear_min_clear_mm=round(float(gb.min()) * 1e3, 1),
                   gear_min_box=BN[int(gb.argmin())], end_gear_xy_mm=round(float(np.linalg.norm(gp[:2] - np.array(GOAL_G[:2]))) * 1e3, 2),
                   end_gear_z=round(float(gp[2]), 4), end_gear_tilt=round(tilt_of(gq), 2))
        return out


def ge_from_record(d, i):
    return rel(d["ee"][i].numpy(), d["ee_quat"][i].numpy(), d["gear"][i].numpy(), d["gear_quat"][i].numpy())


def proxy_states(hp, n, seed=0):
    """daytime stand-in for the lift states: real grasp geometry, synthetic arm pose (gripper down, reset yaw +- 30 deg, gear 5 cm up)"""
    g = torch.Generator().manual_seed(seed); recs = []
    for f in ("insert_handoff/record/train.pt", "insert_handoff/record/test.pt"):
        recs.append(torch.load(os.path.join(EXP, f), weights_only=False))
    D = {k: torch.cat([r[k] for r in recs]) for k in ("ee", "ee_quat", "gear", "gear_quat", "inhand")}
    idx = torch.randperm(len(D["inhand"]), generator=g)[:n]
    q_reset = np.array([1.0229641702608205e-05, 0.6536505818367004, -0.7567964196205139, 0.00014367490075528622])  # plan_check.json fk_reset
    Q_RESET = [-0.146, -0.895, 0.659, -1.335, -1.571, 0.0]
    out = []
    for i in idx.tolist():
        ge = ge_from_record(D, i); yaw = (float(torch.rand(1, generator=g)) * 2 - 1) * math.radians(30)
        qe = qmul(np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]), q_reset)
        gxy = np.array([0.72 + 0.06 * float(torch.rand(1, generator=g)), -0.10 + 0.20 * float(torch.rand(1, generator=g))])
        gpos = np.r_[gxy, 0.195 + 0.05]; pe = gpos - qrot(qe, ge[0])
        gl = GoalToolPose.from_poses({"ee_point": Pose(position=torch.tensor([pe], device=dev, dtype=torch.float32), quaternion=torch.tensor([qe], device=dev, dtype=torch.float32))}, num_goalset=1) \
            if hp.n_goal == 1 else GoalToolPose.from_poses({"ee_point": Pose(position=torch.tensor([pe] * hp.n_goal, device=dev, dtype=torch.float32),
                                                                             quaternion=torch.tensor([qe] * hp.n_goal, device=dev, dtype=torch.float32))}, num_goalset=hp.n_goal)
        ns = hp.nw_orig.ik_solver.config.num_seeds
        seed_c = torch.tensor(Q_RESET, device=dev).view(1, 1, 6) + 0.1 * torch.randn(1, ns, 6, device=dev)
        r = hp.nw_orig.ik_solver.solve_pose(gl, return_seeds=1, current_state=hp.js(hp.nw_orig, Q_RESET), seed_config=seed_c)
        if not bool(r.success.view(-1)[0]): continue
        out.append(dict(q=r.solution.view(-1, 6)[0].cpu().numpy(), ge=ge, inhand=float(D["inhand"][i]), src=i))
    return out


def summarize(rows, title):
    bins = ((0, 15), (15, 30), (30, 60), (60, 181)); L = [f"### {title}\n", "| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    q = lambda v, p: float(np.quantile(v, p)) if len(v) else float("nan")
    for lo, hi in bins + ((0, 181),):
        R = [r for r in rows if lo <= r["inhand"] < hi]; ok = [r for r in R if r["ok"]]
        if not R: continue
        fc = [sum(r["reason"] == k for r in R) for k in ("joint range (start)", "IK impossible", "joint range (goal)", "goal collision", "start collision", "path (trajopt)")]
        lab = f"{lo}–{hi if hi < 181 else ''}°" if (lo, hi) != (0, 181) else "**all**"
        if hi == 181 and lo == 60: lab = "60°+"
        L.append(f"| {lab} | {len(R)} | {100 * len(ok) / len(R):.1f} | {' / '.join(map(str, fc))} | {q([r['plan_s'] for r in R], .5):.2f} / {q([r['plan_s'] for r in R], .9):.2f} | "
                 f"{q([r['duration_s'] for r in ok], .5):.2f} / {q([r['duration_s'] for r in ok], .9):.2f} | {q([r['joint_path_rad'] for r in ok], .5):.2f} | {q([r['ee_path_m'] for r in ok], .5):.2f} | "
                 f"{100 * np.mean([r['goal_in_core'] for r in ok]) if ok else float('nan'):.1f} | {q([r['robot_min_clear_mm'] for r in ok], .1):.0f} / {q([r['gear_min_clear_mm'] for r in ok], .1):.0f} | {q([r['jerk_max'] for r in ok], .5):.0f} |")
    from collections import Counter
    gc = Counter(r.get("goal_coll") for r in rows if r["reason"] == "goal collision")
    if gc: L.append("\nGoal collision (IK solution found without the scene; closest object at that solution): " + ", ".join(f"{k} {v}" for k, v in gc.most_common()))
    ok = [r for r in rows if r["ok"]]
    if ok:
        L.append(f"\nPlanned paths: closest box for the robot {dict(Counter(r['robot_min_box'] for r in ok).most_common(3))}, for the gear {dict(Counter(r['gear_min_box'] for r in ok).most_common(3))}; "
                 f"robot clearance < 3 mm in {100 * np.mean([r['robot_min_clear_mm'] < 3 for r in ok]):.1f} %, gear < 3 mm in {100 * np.mean([r['gear_min_clear_mm'] < 3 for r in ok]):.1f} % (sphere model); "
                 f"gear at the path end: xy p90 {np.quantile([r['end_gear_xy_mm'] for r in ok], .9):.1f} mm, tilt p90 {np.quantile([r['end_gear_tilt'] for r in ok], .9):.1f}°")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--proxy", type=int, default=0); ap.add_argument("--states", default=None); ap.add_argument("--serve", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HO, "plan_offline")); ap.add_argument("--max", type=int, default=100000); ap.add_argument("--no_diag", action="store_true")
    a = ap.parse_args(); torch.manual_seed(0)
    hp = HybridPlanner(diag=not a.no_diag)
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
    if a.proxy:
        S = proxy_states(hp, a.proxy); title = f"Proxy lift states (daytime dry run): {len(S)} of {a.proxy} grasp geometries from model_8800 hand-off records, synthetic arm pose"
    else:
        d = torch.load(a.states, weights_only=False); n = min(a.max, len(d["q"]))
        S = [dict(q=d["q"][i, :6].numpy(), ge=ge_from_record(d, i), inhand=float(d["inhand"][i]), src=i) for i in range(n)]; title = f"Recorded lift states {os.path.basename(a.states)} (n {n})"
    rows = []; t0 = time.time()
    for k, s in enumerate(S):
        r = hp.plan(s["q"], s["ge"]); r["inhand"] = s["inhand"]; r["src"] = s["src"]; r.pop("traj", None); r.pop("start_ee_pos", None); r.pop("start_ee_quat", None); rows.append(r)
        if k % 50 == 0: print(k, round(time.time() - t0), "s", r.get("reason") or "ok", flush=True)
    md = summarize(rows, title); print(md, flush=True)
    json.dump(dict(rows=rows, title=title), open(a.out + ".json", "w")); open(a.out + ".md", "w").write(md + "\n")
    print("saved", a.out, flush=True)
