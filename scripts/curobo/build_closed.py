"""Step B (11-30): closed-gripper cuRobo robot for the gear-attached demo. Nothing in experiments/curobo_prep is changed.
1. URDF copy (experiments/curobo_prep/ur5_robotiq_2f85.urdf -> out/ur5_robotiq_2f85_closed_large.urdf): the 2F-85 fixed joints
   get the closed-on-large-gear link poses measured in Isaac (grip_probe.json, finger_joint 0.262 rad). URDF link frames are the
   USD body frames (usd_to_urdf.py), so origin = T_parent(closed)^-1 T_child(closed), both from the sim, in the wrist_3 frame.
2. Collision spheres + self-collision matrix refit with the same RobotBuilder settings as build_robot.py (MorphIt, seed 42).
3. Adds the `attached_object` link (child of ee_point, identity) with 48 sphere slots for the gear; it ignores self collision
   with the gripper links (the fingers hold it).
Writes out/ur5_robotiq_2f85_closed_large.yml. Run with PYTHONPATH=~/curobo_pydeps."""
import sys, types, os, json, math, re
class _Stub(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return object
for m in ("viser", "viser.transforms", "viser.extras"): sys.modules[m] = _Stub(m)
import numpy as np, torch, yaml
from curobo.robot_builder import RobotBuilder

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out"); SRC = os.path.expanduser("~/shelf_retrieval/experiments/curobo_prep")
# 12-03 option GRIP_GEAR=medium|small (default large, unchanged): fingers closed on that gear (grip_probe_<gear>.json) -> *_closed_<gear>.*
GRIP_GEAR = os.environ.get("GRIP_GEAR", "large"); SUF = "" if GRIP_GEAR == "large" else "_" + GRIP_GEAR
G = json.load(open(os.path.join(OUT, f"grip_probe{SUF}.json")))["body_rel_wrist3"]
SIM = {"gripper_base": "base_link_0"}
def T(name):
    r = G[SIM.get(name, name)]; w, x, y, z = r["quat"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = r["pos"]; return M
def rpy(R):  # URDF: R = Rz(yaw) Ry(pitch) Rx(roll)
    p_ = math.asin(-max(-1, min(1, R[2, 0]))); return math.atan2(R[2, 1], R[2, 2]), p_, math.atan2(R[1, 0], R[0, 0])
GRIP_LINKS = {"gripper_base", "left_outer_knuckle", "left_outer_finger", "left_inner_finger", "left_inner_knuckle",
              "right_outer_knuckle", "right_outer_finger", "right_inner_finger", "right_inner_knuckle"}
u = open(os.path.join(SRC, "ur5_robotiq_2f85.urdf")).read(); changed = []
def fix(mo):
    s = mo.group(0); par = re.search(r'<parent link="([^"]+)"', s).group(1); ch = re.search(r'<child link="([^"]+)"', s).group(1)
    if par not in GRIP_LINKS or ch not in GRIP_LINKS: return s
    M = np.linalg.inv(T(par)) @ T(ch); r_, p_, y_ = rpy(M[:3, :3]); t = M[:3, 3]
    changed.append((par, ch, np.round(t * 1000, 2).tolist(), [round(math.degrees(v), 2) for v in (r_, p_, y_)]))
    return re.sub(r'<origin xyz="[^"]*" rpy="[^"]*"/>', f'<origin xyz="{t[0]:.6f} {t[1]:.6f} {t[2]:.6f}" rpy="{r_:.6f} {p_:.6f} {y_:.6f}"/>', s)
u = re.sub(r'<joint name="[^"]+" type="fixed">.*?</joint>', fix, u)
URDF = os.path.join(OUT, f"ur5_robotiq_2f85_closed_{GRIP_GEAR}.urdf"); open(URDF, "w").write(u)
for c in changed: print("JOINT", c[0], "->", c[1], "xyz mm", c[2], "rpy deg", c[3], flush=True)
YML = os.path.join(OUT, f"ur5_robotiq_2f85_closed_{GRIP_GEAR}.yml")
if not os.environ.get("PATCH_ONLY"):
  torch.manual_seed(42); np.random.seed(42)
  b = RobotBuilder(urdf_path=URDF, asset_path=SRC, tool_frames=["ee_point"])
  b.fit_collision_spheres(sphere_density=1.0, compute_metrics=True, clip_links={"base_link": ("z", 0.0)})
  print("spheres", b.num_spheres, "links", b.collision_link_names, flush=True)
  b.compute_collision_matrix(prune_collisions=True, num_samples=2000)
  cfg = b.build(); b.save(cfg, YML)
# attached_object link for the held gear
y = yaml.safe_load(open(YML)); k = y["robot_cfg"]["kinematics"] if "robot_cfg" in y else y.get("kinematics", y)
k["extra_links"] = {"attached_object": {"fixed_transform": [0, 0, 0, 1, 0, 0, 0], "joint_name": "attach_joint", "joint_type": "FIXED",
                                        "link_name": "attached_object", "parent_link_name": "ee_point"}}
k["extra_collision_spheres"] = {"attached_object": 48}
if "attached_object" not in k["collision_link_names"]: k["collision_link_names"].append("attached_object")
k.setdefault("self_collision_buffer", {})["attached_object"] = 0.0
ign = k.setdefault("self_collision_ignore", {}); ign["attached_object"] = sorted(GRIP_LINKS | {"wrist_3_link", "wrist_2_link"})
yaml.safe_dump(y, open(YML, "w"), sort_keys=False)
print("saved", YML, "+ 48 attached slots", flush=True)
