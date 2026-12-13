"""PPT COPY (11-30) of experiments/curobo_prep/plan_check.py: same planner, scene and goals; also saves each interpolated joint
trajectory and the collision spheres at the planning poses to final_videos/1130_ppt/raw/curobo_traj.json (plan_check.json untouched).
cuRobo planning check (11-28): does cuRobo plan  pre-grasp over the gear in shelf 1  <->  home  <->  pre-insert over the
large axle of the 3-axle base, with shelf 1, shelf 2 and the 3-axle base as obstacles?

Robot: ur5_robotiq_2f85.yml (build_robot.py; gripper fixed open), tool frame ee_point = wrist_3_link + 13 cm (the env's EE).
Frames: robot base = env origin, no rotation, so the env-frame shelf boxes are used as they are.
Run with PYTHONPATH=~/curobo_pydeps (cuda-core kernel backend, kept out of the shared Isaac venv)."""
import json, math, os, sys, types, time
class _Stub(types.ModuleType):  # viser (viewer) is not usable in this venv; nothing here visualises
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return object
for m in ("viser", "viser.transforms", "viser.extras"):
    sys.modules[m] = _Stub(m)
import torch
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState

D = os.path.expanduser("~/shelf_retrieval/experiments/curobo_prep"); TRAJ = {}
dev = torch.device("cuda")
# ---- scene (env frame, from the CarryFix scene cfg / shelf monitor printout; 3-axle base from scene_boxes.json) ----
BOXES = {  # name: (lo, hi)
    "shelf_floor": ([0.55, -0.415, 0.12], [0.97, 0.415, 0.2]), "shelf_ceiling": ([0.55, -0.415, 0.85], [0.97, 0.415, 0.87]),
    "shelf_left_wall": ([0.55, 0.405, 0.2], [0.97, 0.485, 1.52]), "shelf_right_wall": ([0.55, -0.485, 0.2], [0.97, -0.405, 1.52]),
    "shelf_back_wall": ([0.95, -0.415, 0.2], [1.03, 0.415, 0.85]), "shelf2_ceiling": ([0.55, -0.415, 1.52], [0.97, 0.415, 1.54]),
    "shelf2_back_wall": ([0.95, -0.415, 0.87], [0.97, 0.415, 1.52]),
    "shelf2b_floor": ([-0.415, 0.55, 0.22], [0.415, 0.97, 0.3]), "shelf2b_ceiling": ([-0.415, 0.55, 0.95], [0.415, 0.97, 0.97]),
    "shelf2b_wall_xneg": ([-0.485, 0.55, 0.3], [-0.405, 0.97, 0.97]), "shelf2b_wall_xpos": ([0.405, 0.55, 0.3], [0.485, 0.97, 0.97]),
    "shelf2b_back_wall": ([-0.415, 0.95, 0.3], [0.415, 1.03, 0.95]),
    "ground": ([-1.5, -1.5, -0.10], [1.5, 1.5, -0.005]),
}
bb = json.load(open(os.path.join(D, "scene_boxes.json")))["gear_base_3axle_local"]
BASE_POS = (-0.02025, 0.62, 0.30)
BOXES["gear_base_3axle"] = ([bb[0][i] + BASE_POS[i] for i in range(3)], [bb[1][i] + BASE_POS[i] for i in range(3)])
scene = {"cuboid": {n: {"dims": [h - l for l, h in zip(lo, hi)], "pose": [(l + h) / 2 for l, h in zip(lo, hi)] + [1, 0, 0, 0]} for n, (lo, hi) in BOXES.items()}}

Q_RESET = [-0.146, -0.895, 0.659, -1.335, -1.571, 0.0]  # env reset pose: EE at (0.75, 0, 0.30) pointing down = pre-grasp over the spawn centre
Q_PREINS_BAND = [1.4822, -0.2171, -1.0946, -0.2678, -1.5661, 5.8312]  # large 3-axle arm offset: gear upright on the large axle (z ~0.335)
HOME_CANDIDATES = {  # judgement: a folded pose between the two shelves (shoulder pan ~45 deg), above both shelf floors
    "home_a": [0.785, -1.571, 1.571, -1.571, -1.571, 0.0],
    "home_b": [0.785, -1.9, 1.9, -1.571, -1.571, 0.0],
    "home_c": [0.785, -1.3, 1.2, -1.471, -1.571, 0.0],
}

out = {"scene_boxes": BOXES}
t0 = time.time()
cfg = MotionPlannerCfg.create(robot=os.path.join(D, "ur5_robotiq_2f85.yml"), scene_model=scene)
planner = MotionPlanner(cfg)
planner.warmup(enable_graph=True, num_warmup_iterations=3)
names = planner.joint_names; print("joints", names, "tool frames", planner.tool_frames, "setup", round(time.time() - t0, 1), "s", flush=True)
assert names[:6] == ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"], names


def js(q): return JointState.from_position(torch.tensor([q], device=dev, dtype=torch.float32), joint_names=names)


def fk(q):
    ks = planner.compute_kinematics(js(q))
    tp = ks.tool_poses if hasattr(ks, "tool_poses") else ks.ee_pose
    p = tp.get_link_pose("ee_point") if hasattr(tp, "get_link_pose") else tp
    return p.position.view(-1)[:3].tolist(), p.quaternion.view(-1)[:4].tolist()


def zdir(qwxyz):
    w, x, y, z = qwxyz; return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]


# ---- 1. kinematics check against the simulation ----
p, qt = fk(Q_RESET); out["fk_reset"] = dict(pos=p, quat=qt, approach_axis=zdir(qt))
print("FK reset pose: EE", [round(v, 4) for v in p], "approach axis", [round(v, 3) for v in zdir(qt)], "(sim: EE (0.75, 0, 0.30), pointing down)", flush=True)
p_ins, q_ins = fk(Q_PREINS_BAND); out["fk_preins_band"] = dict(pos=p_ins, quat=q_ins)
print("FK large-axle band pose: EE", [round(v, 4) for v in p_ins], "axis", [round(v, 3) for v in zdir(q_ins)], "(sim: gear root ~(-0.0555, 0.62, 0.335); EE ~13 mm above the root)", flush=True)


# ---- 2. collision state of the fixed configurations ----
def clearance(q):
    from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
    global _CC
    if "_CC" not in globals():
        _CC = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(robot_config=os.path.join(D, "ur5_robotiq_2f85.yml"), scene_model=scene, collision_activation_distance=0.0))
    x = torch.tensor(q, device=dev, dtype=torch.float32).view(-1, 1, 6)
    sd, selfd = _CC.get_scene_self_collision_distance_from_joints(x)
    return [float(v) for v in sd.view(-1)], [float(v) for v in selfd.view(-1)]


try:
    for nm, q in [("reset/pre-grasp", Q_RESET), ("preins_band", Q_PREINS_BAND)] + list(HOME_CANDIDATES.items()):
        sd, selfd = clearance([q]); out.setdefault("collision_cost", {})[nm] = dict(scene=sd[0], self=selfd[0])
        print(f"collision cost {nm:16s} scene {sd[0]:.4f} self {selfd[0]:.4f}  (0 = free)", flush=True)
except Exception as ex:  # the checker API is optional for the plans below
    print("collision checker not available:", repr(ex)[:200], flush=True)


def goal(pos, quat):
    return GoalToolPose(tool_frames=planner.tool_frames, position=torch.tensor([[[[pos]]]], device=dev, dtype=torch.float32).view(1, 1, 1, 1, 3),
                        quaternion=torch.tensor([[[[quat]]]], device=dev, dtype=torch.float32).view(1, 1, 1, 1, 4))


def report(tag, res, t):
    ok = res is not None and bool(res.success.any())
    r = dict(success=ok, plan_time_s=round(t, 2))
    if ok:
        tr = res.get_interpolated_plan(); P = tr.position.view(-1, tr.position.shape[-1])
        r.update(waypoints=int(P.shape[0]), duration_s=round(P.shape[0] * planner.trajopt_solver.config.interpolation_dt, 2),
                 start=[round(v, 3) for v in P[0].tolist()], end=[round(v, 3) for v in P[-1].tolist()])
        try:
            sd, selfd = clearance(P.tolist()); r.update(max_scene_cost_along=max(sd), max_self_cost_along=max(selfd))
        except Exception:
            pass
        r["_end_q"] = P[-1].tolist(); TRAJ[tag] = dict(q=P[:, :6].tolist(), dt=float(planner.trajopt_solver.config.interpolation_dt))
    print(f"PLAN {tag:42s} {'OK  ' if ok else 'FAIL'} " + json.dumps({k: v for k, v in r.items() if not k.startswith('_')}), flush=True)
    out.setdefault("plans", {})[tag] = {k: v for k, v in r.items() if not k.startswith("_")}
    return r


# pick the first home candidate that is collision-free
home_name, home = None, None
for nm, q in HOME_CANDIDATES.items():
    cc = out.get("collision_cost", {}).get(nm)
    if cc is None or (cc["scene"] <= 0 and cc["self"] <= 0):
        home_name, home = nm, q; break
if home is None: home_name, home = "home_a", HOME_CANDIDATES["home_a"]
out["home"] = dict(name=home_name, q=home, ee=fk(home)[0]); print("HOME", home_name, home, "EE", [round(v, 3) for v in fk(home)[0]], flush=True)

pre_ins_pos = [p_ins[0], p_ins[1], p_ins[2] + 0.05]  # gear 5 cm above the band pose (above the axle tip)
# 1) pre-grasp (spawn centre) -> home
t = time.time(); r1 = report("pre-grasp(centre) -> home [cspace]", planner.plan_cspace(js(home), js(Q_RESET)), time.time() - t)
# 2) home -> pre-insert (pose goal)
t = time.time(); r2 = report("home -> pre-insert [pose]", planner.plan_pose(goal(pre_ins_pos, q_ins), js(home)), time.time() - t)
# 3) pre-insert -> home
q_pi = r2.get("_end_q", Q_PREINS_BAND)
t = time.time(); report("pre-insert -> home [cspace]", planner.plan_cspace(js(home), js(q_pi)), time.time() - t)
# 4) home -> pre-grasp over the gear at the corners of the spawn range (gear root z 0.20, EE 10 cm above, pointing down)
for dx, dy in ((0, 0), (0.03, 0.10), (0.03, -0.10), (-0.03, 0.10), (-0.03, -0.10)):
    pos = [0.75 + dx, dy, 0.30]
    t = time.time(); report(f"home -> pre-grasp gear ({0.75 + dx:.2f}, {dy:+.2f})", planner.plan_pose(goal(pos, qt), js(home)), time.time() - t)
# 5) direct: pre-grasp (centre) -> pre-insert
t = time.time(); report("pre-grasp(centre) -> pre-insert [pose]", planner.plan_pose(goal(pre_ins_pos, q_ins), js(Q_RESET)), time.time() - t)
SPH = {}
for nm, q in (("home", home), ("pre-grasp", Q_RESET), ("pre-insert", q_pi)):
    try:
        ks = planner.compute_kinematics(js(q)); sp = getattr(ks, "robot_spheres", None)
        if sp is None: sp = getattr(ks, "link_spheres", None)
        SPH[nm] = dict(q=list(q), spheres=sp.view(-1, 4).tolist())
    except Exception as ex:
        print("spheres failed", nm, repr(ex), [k for k in dir(ks) if not k.startswith("_")][:40], flush=True)
json.dump(dict(traj=TRAJ, spheres=SPH, home=home, plans=out.get("plans")), open(os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/raw/curobo_traj.json"), "w"))
print("SAVED curobo_traj.json", len(TRAJ), "trajectories", list(SPH), flush=True)
