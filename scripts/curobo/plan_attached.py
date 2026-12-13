"""Step C (11-30): cuRobo plan with the large gear held (closed-gripper robot from build_closed.py + gear attached as an
attached object), from a pose with the gear lifted out of the shelf-1 opening (grip_probe.json start_q, EE (0.42, 0, 0.45),
gripper down, gear upright) to the pre-insert pose over the large axle (same goal as plan_check.py: large-axle band pose
raised 5 cm, gear upright). Same scene boxes, same planner settings as experiments/curobo_prep/plan_check.py.
Comparison: (a) the same start -> pre-insert with the closed gripper but no gear, (b) the empty-hand 11-28 plan
pre-grasp(centre) -> pre-insert (open gripper, from final_videos/1130_ppt/raw/curobo_traj.json).
Clearance is computed from the robot / gear collision spheres (cuRobo FK) to the scene boxes (signed distance, >0 = free).
Writes out/plan_attached.json. Run with PYTHONPATH=~/curobo_pydeps."""
import json, math, os, sys, types, time
class _Stub(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return object
for m in ("viser", "viser.transforms", "viser.extras"): sys.modules[m] = _Stub(m)
import numpy as np, torch
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState
from curobo._src.geom.types import Mesh, Cylinder
from curobo._src.types.pose import Pose
from curobo._src.geom.sphere_fit.types import SphereFitType

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out"); SRC = os.path.expanduser("~/shelf_retrieval/experiments/curobo_prep")
dev = torch.device("cuda")
GP = json.load(open(os.path.join(OUT, "grip_probe.json")))
BOXES = {k: tuple(v) for k, v in json.load(open(os.path.join(SRC, "plan_check.json")))["scene_boxes"].items()}
scene = {"cuboid": {n: {"dims": [h - l for l, h in zip(lo, hi)], "pose": [(l + h) / 2 for l, h in zip(lo, hi)] + [1, 0, 0, 0]} for n, (lo, hi) in BOXES.items()}}
Q_PREINS_BAND = [1.4822, -0.2171, -1.0946, -0.2678, -1.5661, 5.8312]
START = GP["start_q"]
R = {}

def make(yml):
    t0 = time.time(); pl = MotionPlanner(MotionPlannerCfg.create(robot=yml, scene_model=scene)); pl.warmup(enable_graph=True, num_warmup_iterations=3)
    print("planner", os.path.basename(yml), "setup", round(time.time() - t0, 1), "s", flush=True); return pl
def js(pl, q): return JointState.from_position(torch.tensor([q], device=dev, dtype=torch.float32), joint_names=pl.joint_names)
def ee_pose(pl, q):
    ks = pl.compute_kinematics(js(pl, q)); tp = ks.tool_poses.get_link_pose("ee_point"); return tp
def spheres(pl, Q):
    out = []
    for q in Q:
        ks = pl.compute_kinematics(js(pl, q)); sp = getattr(ks, "robot_spheres", None)
        out.append(sp.view(-1, 4))
    return torch.stack(out)  # (T, S, 4) world (= env) frame
LO = torch.tensor([v[0] for v in BOXES.values()], device=dev); HI = torch.tensor([v[1] for v in BOXES.values()], device=dev); BN = list(BOXES)
def clearance(S):  # sphere surface to box signed distance, min over path, per box; radius <= 0 = unused slot
    c = (LO + HI) / 2; h = (HI - LO) / 2
    q = (S[..., None, :3] - c).abs() - h; d = q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0) - S[..., 3:4]
    d = torch.where(S[..., 3:4] > 0, d, torch.full_like(d, 9.0))
    return d  # (T, S, B)
def goal(pl, pos, quat):
    return GoalToolPose(tool_frames=pl.tool_frames, position=torch.tensor([pos], device=dev, dtype=torch.float32).view(1, 1, 1, 1, 3),
                        quaternion=torch.tensor([quat], device=dev, dtype=torch.float32).view(1, 1, 1, 1, 4))
def metrics(pl, P, dt, tag, plan_t, att_idx=None):
    P = np.asarray(P); jl = float(np.abs(np.diff(P[:, :6], axis=0)).sum()); EE = np.array([ee_pose(pl, q.tolist()).position.view(-1)[:3].tolist() for q in P])
    el = float(np.linalg.norm(np.diff(EE, axis=0), axis=1).sum())
    d = clearance(spheres(pl, P.tolist()))  # (T,S,B)
    r = dict(plan_time_s=round(plan_t, 3), waypoints=int(len(P)), duration_s=round(len(P) * dt, 2), joint_path_rad=round(jl, 3), ee_path_m=round(el, 3),
             ee_min_z=round(float(EE[:, 2].min()), 3), ee_max_z=round(float(EE[:, 2].max()), 3), ee_x_range=[round(float(EE[:, 0].min()), 3), round(float(EE[:, 0].max()), 3)],
             ee_y_range=[round(float(EE[:, 1].min()), 3), round(float(EE[:, 1].max()), 3)], start=np.round(P[0], 3).tolist(), end=np.round(P[-1], 3).tolist(),
             ee_start=np.round(EE[0], 3).tolist(), ee_end=np.round(EE[-1], 3).tolist())
    rob = d if att_idx is None else d[:, [i for i in range(d.shape[1]) if i not in att_idx]]
    mr = rob.min(0).values.min(0).values; r["robot_min_clear_mm"] = {BN[b]: round(float(mr[b]) * 1000, 1) for b in range(len(BN)) if float(mr[b]) < 0.3}
    if att_idx is not None:
        mg = d[:, att_idx].min(0).values.min(0).values; r["gear_min_clear_mm"] = {BN[b]: round(float(mg[b]) * 1000, 1) for b in range(len(BN)) if float(mg[b]) < 0.3}
    print("METRICS", tag, json.dumps(r), flush=True); R[tag] = r; return EE

pl = make(os.path.join(OUT, "ur5_robotiq_2f85_closed_large.yml"))
assert pl.joint_names[:6][0] == "shoulder_pan_joint"
tp = ee_pose(pl, Q_PREINS_BAND); p_ins = tp.position.view(-1).tolist(); q_ins = tp.quaternion.view(-1).tolist()
pre_ins = [p_ins[0], p_ins[1], p_ins[2] + 0.05]
print("goal pre-insert EE", [round(v, 4) for v in pre_ins], "quat", [round(v, 4) for v in q_ins], flush=True)
dt = pl.trajopt_solver.config.interpolation_dt
# (a) closed gripper, no gear, same start
t = time.time(); res = pl.plan_pose(goal(pl, pre_ins, q_ins), js(pl, START)); ta = time.time() - t
ok_a = res is not None and bool(res.success.any()); print("PLAN closed-no-gear", ok_a, round(ta, 2), flush=True)
TRAJ = {}
if ok_a:
    P = res.get_interpolated_plan().position.view(-1, 6).cpu().numpy(); TRAJ["closed_no_gear"] = P.tolist(); metrics(pl, P, dt, "closed_no_gear", ta)
# attach the gear: mesh from the Isaac USD (gear root frame), world pose = EE(start) * gear_in_ee (measured grasp)
V, F = [], []
for ln in open(os.path.join(OUT, "gear_large.obj")):
    if ln.startswith("v "): V.append([float(x) for x in ln.split()[1:4]])
    elif ln.startswith("f "): F.append([int(x) - 1 for x in ln.split()[1:4]])
gear = Mesh(name="gear_large", pose=[0, 0, 0, 1, 0, 0, 0], vertices=V, faces=F)
ee0 = ee_pose(pl, START); g_in = Pose(position=torch.tensor([GP["gear_in_ee_pos"]], device=dev), quaternion=torch.tensor([GP["gear_in_ee_quat"]], device=dev))
gw = ee0.multiply(g_in); print("gear world pose at start", gw.position.view(-1).tolist(), gw.quaternion.view(-1).tolist(), flush=True)
am = pl.attachment_manager; t = time.time()
# explicit spheres from the USD gear size (gear root frame: outer radius 30.98 mm, body z 5..30 mm), conservative cover:
# 2 layers (z 11 / 24 mm) x (centre r 12 mm + 10 rim spheres r 10.5 mm on a 21.5 mm circle) -> reach 32 mm, z 0.5..34.5 mm
SP = []
for z in (0.011, 0.024):
    SP.append([0, 0, z, 0.012])
    for i in range(10): SP.append([0.0215 * math.cos(2 * math.pi * i / 10), 0.0215 * math.sin(2 * math.pi * i / 10), z, 0.0105])
SPT = torch.tensor(SP, device=dev, dtype=torch.float32)
am.update(SPT, js(pl, START), link_name="attached_object", world_objects_pose_offset=gw); am._attached_link_name = "attached_object"
how = "22 explicit spheres from the USD size (r 31 mm, z 5..30 mm)"
try:  # for reference only: what MorphIt makes of the mesh
    mf = am.fit_spheres([gear], num_spheres=40, sphere_fit_type=SphereFitType.MORPHIT); print("reference MorphIt fit of the mesh:", mf.shape[0], "spheres", flush=True)
except Exception as ex: print("MorphIt reference failed", repr(ex)[:200], flush=True)
class _F: num_spheres = len(SP)
fit = _F; print("ATTACHED", how, "spheres", fit.num_spheres, "fit s", round(time.time() - t, 2), flush=True)
kp = am.kinematics_params; att_idx = kp.get_sphere_index_from_link_name("attached_object").tolist()
att_idx = att_idx[:fit.num_spheres]
S0 = spheres(pl, [START])[0]; ga = S0[att_idx].cpu().numpy(); print("gear spheres at start: centre mean", ga[:, :3].mean(0).round(4).tolist(), "z range", [round(float(ga[:, 2].min()), 4), round(float(ga[:, 2].max()), 4)], "r range", [round(float(ga[:, 3].min()), 4), round(float(ga[:, 3].max()), 4)], flush=True)
d0 = clearance(S0[None])[0]; print("START clearance robot min mm", round(float(d0[[i for i in range(d0.shape[0]) if i not in att_idx]].min()) * 1000, 1), "gear min mm", round(float(d0[att_idx].min()) * 1000, 1), flush=True)
# (main) gear attached
t = time.time(); res = pl.plan_pose(goal(pl, pre_ins, q_ins), js(pl, START)); tg = time.time() - t
ok = res is not None and bool(res.success.any()); print("PLAN gear-attached", ok, round(tg, 2), flush=True)
if ok:
    P = res.get_interpolated_plan().position.view(-1, 6).cpu().numpy(); TRAJ["gear_attached"] = P.tolist(); metrics(pl, P, dt, "gear_attached", tg, att_idx)
    Sg = spheres(pl, P.tolist())[:, att_idx].cpu().numpy(); TRAJ["gear_spheres_start"] = Sg[0].tolist(); TRAJ["gear_spheres_end"] = Sg[-1].tolist()
else:
    R["gear_attached"] = dict(success=False, plan_time_s=round(tg, 3), status=str(getattr(res, "status", None)))
# control: a probe box overlapping only the gear rim at the start pose (+x side, away from the fingers) must make the start
# state invalid with the gear attached and valid without it
gx, gy, gz = gw.position.view(-1).tolist()
Srob = spheres(pl, [START])[0]; Srob = Srob[[i for i in range(Srob.shape[0]) if i not in att_idx and float(Srob[i, 3]) > 0]]
best = None
for k in range(16):  # rim side whose probe box is farthest from every robot sphere
    th = 2 * math.pi * k / 16; c = torch.tensor([gx + 0.031 * math.cos(th), gy + 0.031 * math.sin(th), gz + 0.0175], device=dev); hb = torch.tensor([0.005, 0.005, 0.008], device=dev)
    qd = (Srob[:, :3] - c).abs() - hb; dd = float((qd.clamp(min=0).norm(dim=-1) + qd.max(dim=-1).values.clamp(max=0) - Srob[:, 3]).min())
    if best is None or dd > best[0]: best = (dd, c.tolist())
print("probe box robot clearance mm", round(best[0] * 1000, 1), "at", [round(v, 4) for v in best[1]], flush=True)
PROBE = {"probe": {"dims": [0.010, 0.010, 0.016], "pose": best[1] + [1, 0, 0, 0]}}
scene2 = {"cuboid": dict(scene["cuboid"], **PROBE)}
pl2 = MotionPlanner(MotionPlannerCfg.create(robot=os.path.join(OUT, "ur5_robotiq_2f85_closed_large.yml"), scene_model=scene2)); pl2.warmup(enable_graph=False, num_warmup_iterations=1)
r0 = pl2.plan_pose(goal(pl2, pre_ins, q_ins), js(pl2, START)); ok0 = r0 is not None and bool(r0.success.any())
pl2.attachment_manager.update(SPT, js(pl2, START), link_name="attached_object", world_objects_pose_offset=gw)
r1 = pl2.plan_pose(goal(pl2, pre_ins, q_ins), js(pl2, START)); ok1 = r1 is not None and bool(r1.success.any())
R["control_probe_box"] = dict(box=PROBE["probe"], box_robot_clearance_mm=round(best[0] * 1000, 1), plan_without_gear=ok0, plan_with_gear=ok1, status_with_gear=str(getattr(r1, "status", None))[:200])
print("CONTROL probe box on the gear rim: plan without gear", ok0, "| with gear", ok1, "status", str(getattr(r1, "status", None))[:120], flush=True)
# (b) the 11-28 empty-hand plan pre-grasp(centre) -> pre-insert, metrics with the closed-gripper model minus the gear (arm kinematics identical)
am.detach()

old = json.load(open(os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/raw/curobo_traj.json")))
Pold = np.array(old["traj"]["pre-grasp(centre) -> pre-insert [pose]"]["q"]); pt = old["plans"]["pre-grasp(centre) -> pre-insert [pose]"]["plan_time_s"]
metrics(pl, Pold, old["traj"]["pre-grasp(centre) -> pre-insert [pose]"]["dt"], "empty_pregrasp_to_preinsert_1128", pt)
json.dump(dict(metrics=R, traj=TRAJ, dt=dt, start=START, goal=dict(pos=pre_ins, quat=q_ins), attach=how, n_gear_spheres=int(fit.num_spheres), grip=dict((k, GP[k]) for k in ("gear_in_ee_pos", "gear_in_ee_quat", "finger_joints", "inhand_deg"))),
          open(os.path.join(OUT, "plan_attached.json"), "w"), indent=1)
print("SAVED", flush=True)
