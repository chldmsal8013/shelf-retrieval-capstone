"""cuRobo visuals for the 11/30 PPT (test-only, no env/code change):
  c1  UR5+Robotiq at the home pose with the 88 cuRobo collision spheres overlaid (translucent), front / oblique, and spheres only
  c2  cuRobo world boxes (shelf 1 / shelf 2 / 3-axle base) overlaid on the real scene, one colour per group
  c3  robot at the three planning poses (pre-grasp, home, pre-insert)
  c4  replay of the planned joint paths (raw/curobo_traj.json, plan_traj.py) in Isaac Lab, empty hand (gripper open, gear left on
      the shelf-1 floor), PD tracking at sim rate. Contacts: robot-body PhysX contact report events (robot link <-> other prim, max impulse) + gear displacement.
Scene: Place-CarryFix-Large-V0 with the 3-axle base at PLACE_3AX_BASE_POS (= the cuRobo world), 1 env (env origin = robot base).
usage: python curobo_vid.py --mode stills|paths [--paths i j ...]"""
import argparse, json, math, os, sys
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["stills", "paths"], required=True); p.add_argument("--norender", action="store_true"); p.add_argument("--paths", type=int, nargs="*", default=None)
p.add_argument("--eye", type=float, nargs=3, default=[-0.45, -0.75, 0.95]); p.add_argument("--lookat", type=float, nargs=3, default=[0.40, 0.25, 0.30])
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np, torch, gymnasium as gym, imageio  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from isaaclab.sensors import ContactSensorCfg  # noqa
from shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5 import joint_pos_env_cfg as JC  # noqa
from pxr import UsdGeom, Gf, Sdf, Vt  # noqa
import omni.usd  # noqa

D = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/raw/")
TR = json.load(open(D + "curobo_traj.json"))
TASK = "Isaac-ShelfRetrieval-Place-CarryFix-Large-V0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1); cfg.seed = 42
cfg.scene.peg.spawn.usd_path = os.path.abspath(JC.PLACE_3AX_BASE_USD); cfg.scene.peg.init_state.pos = JC.PLACE_3AX_BASE_POS; cfg.scene.peg.init_state.rot = (1.0, 0, 0, 0)
cfg.scene.robot.spawn.activate_contact_sensors = True
for _c in vars(cfg.commands).values():
    if hasattr(_c, "debug_vis"): _c.debug_vis = False
cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat); cfg.viewer.resolution = (1920, 1080)
cfg.episode_length_s = 1000.0
env = gym.make(TASK, cfg=cfg, render_mode="rgb_array"); e = env.unwrapped; dev = e.device
env.reset()
robot, obj = e.scene["robot"], e.scene["object"]
from omni.physx import get_physx_simulation_interface
from pxr import PhysicsSchemaTools
CONTACTS = {}  # (robot link, other prim) -> max impulse, filled by PhysX contact report events
def _on_contact(headers, data):
    for h in headers:
        a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        r0, r1 = "/Robot" in a0, "/Robot" in a1
        if r0 == r1: continue
        link, other = (a0, a1) if r0 else (a1, a0)
        imp = 0.0
        for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
            d = data[k]; imp = max(imp, (d.impulse[0] ** 2 + d.impulse[1] ** 2 + d.impulse[2] ** 2) ** 0.5)
        key = (link.split("/")[-1], other.replace("/World/envs/env_0/", ""))
        CONTACTS[key] = max(CONTACTS.get(key, 0.0), imp)
_sub = get_physx_simulation_interface().subscribe_contact_report_events(_on_contact)
O = e.scene.env_origins[0]
names = robot.joint_names; AJ = [names.index(n) for n in ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]]
FJ = [i for i, n in enumerate(names) if i not in AJ]
stage = omni.usd.get_context().get_stage()
vc = e.viewport_camera_controller
print("TASK", TASK, "origin", O.tolist(), "joints", names, flush=True)

def frame(eye=None, lookat=None):
    vc.update_view_location(eye=eye or a.eye, lookat=lookat or a.lookat); e.sim.render(); e.sim.render(); return e.render()
def set_q(q6, settle=True):
    q = robot.data.default_joint_pos.clone(); q[0, AJ] = torch.tensor(q6, device=dev, dtype=q.dtype); q[0, FJ] = 0.0
    robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q)
    e.scene.write_data_to_sim(); e.sim.step(render=False); e.scene.update(dt=e.physics_dt)
def wrap(q6, ref):  # cuRobo returns wrist 3 2pi away from the sim offset at pre-insert; keep the planned value (sim limits allow it)
    return q6
def phys_step(qt):  # kinematic replay: the planned joint positions are written every physics step (the arm is exactly on the plan)
    q = robot.data.default_joint_pos.clone(); q[0, AJ] = qt; q[0, FJ] = 0.0
    robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q); e.scene.write_data_to_sim(); e.sim.step(render=False); e.scene.update(dt=e.physics_dt)

if a.mode == "stills":
    from PIL import Image
    poses = {"home": TR["spheres"]["home"]["q"], "pre-grasp": TR["spheres"]["pre-grasp"]["q"], "pre-insert": TR["spheres"]["pre-insert"]["q"]}
    set_q(poses["home"])
    for _ in range(20): frame()  # renderer warm-up (the first frames come out black)
    for nm, q6 in poses.items():  # c3
        set_q(q6);
        for _ in range(3): set_q(q6)
        Image.fromarray(frame()).save(D + f"c3_pose_{nm.replace('-', '')}.png"); print("WROTE c3", nm, flush=True)
    # c2: world boxes (from plan_check.json scene_boxes, env frame) as translucent cubes
    boxes = json.load(open(os.path.expanduser("~/shelf_retrieval/experiments/curobo_prep/plan_check.json")))["scene_boxes"]
    col = lambda n: (0.20, 0.45, 0.95) if n.startswith("shelf_") or n == "shelf2_ceiling" or n == "shelf2_back_wall" else ((0.15, 0.70, 0.30) if n.startswith("shelf2b") else ((0.95, 0.45, 0.10) if "gear_base" in n else None))
    set_q(poses["home"])
    for i, (n, (lo, hi)) in enumerate(boxes.items()):
        c = col(n)
        if c is None: continue
        cube = UsdGeom.Cube.Define(stage, f"/World/cuboxes/b{i}"); cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube); xf.AddTranslateOp().Set(Gf.Vec3d(*[(l + h) / 2 + float(O[k]) for k, (l, h) in enumerate(zip(lo, hi))])); xf.AddScaleOp().Set(Gf.Vec3f(*[h - l for l, h in zip(lo, hi)]))
        cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*c)])); cube.CreateDisplayOpacityAttr(Vt.FloatArray([0.35]))
    for _ in range(3): set_q(poses["home"])
    Image.fromarray(frame([-0.9, -1.1, 1.6], [0.35, 0.3, 0.45])).save(D + "c2_world_boxes.png"); print("WROTE c2", flush=True)
    stage.GetPrimAtPath("/World/cuboxes").SetActive(False)
    # c1: spheres at the home pose
    sp = TR["spheres"]["home"]["spheres"]
    for i, (x, y, z, r) in enumerate(sp):
        if r <= 0: continue
        s_ = UsdGeom.Sphere.Define(stage, f"/World/cusph/s{i}"); s_.CreateRadiusAttr(float(r))
        UsdGeom.Xformable(s_).AddTranslateOp().Set(Gf.Vec3d(x + float(O[0]), y + float(O[1]), z + float(O[2])))
        s_.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.15, 0.70, 0.30)])); s_.CreateDisplayOpacityAttr(Vt.FloatArray([0.45]))
    for _ in range(3): set_q(poses["home"])
    ee_home = [0.267, 0.421, 0.302]
    Image.fromarray(frame([0.30, -0.55, 0.75], [0.12, 0.25, 0.35])).save(D + "c1_spheres_front.png")
    Image.fromarray(frame([-0.45, -0.25, 0.95], [0.12, 0.25, 0.30])).save(D + "c1_spheres_oblique.png")
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/envs/env_0/Robot")).MakeInvisible()
    for p_ in ("/World/envs/env_0/Object",):
        pr = stage.GetPrimAtPath(p_)
        if pr.IsValid(): UsdGeom.Imageable(pr).MakeInvisible()
    for _ in range(3): set_q(poses["home"])
    Image.fromarray(frame([0.30, -0.55, 0.75], [0.12, 0.25, 0.35])).save(D + "c1_spheres_only.png"); print("WROTE c1", len(sp), "spheres", flush=True)
else:
    keys = list(TR["traj"].keys()); sel = a.paths if a.paths is not None else range(len(keys)); RES = {}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from shelf_monitor import ShelfMonitor  # noqa
    MON = ShelfMonitor(e, cfg); BN = MON.box_names; Z1 = torch.zeros(1, dtype=torch.long, device=dev); A1 = torch.ones(1, dtype=torch.bool, device=dev)
    print("MONITOR boxes", BN, flush=True)
    for k in sel:
        tag = keys[k]; P = np.array(TR["traj"][tag]["q"]); dt = TR["traj"][tag]["dt"]
        g0 = obj.data.root_pos_w[0].clone()
        set_q(P[0].tolist())
        for _ in range(5): set_q(P[0].tolist())
        g0 = obj.data.root_pos_w[0].clone()
        wr = imageio.get_writer(D + f"c4_raw_{k}.mp4", fps=50, codec="libx264", pixelformat="yuv420p", ffmpeg_params=["-crf", "14"]) if not a.norender else None
        minD = torch.full((2, len(BN)), 9.0, device=dev)
        pdt = e.physics_dt; n_hold = 25; T_path = (len(P) - 1) * dt; n_steps = int(math.ceil(T_path / pdt)) + int(0.8 / pdt)
        CONTACTS.clear(); track = 0.0; fr_every = max(1, int(round(0.02 / pdt)))
        for _ in range(n_hold if wr else 0): wr.append_data(frame())
        for s in range(n_steps):
            tt = min(s * pdt / dt, len(P) - 1); i0 = int(math.floor(tt)); i1 = min(i0 + 1, len(P) - 1); w = tt - i0
            qt = torch.tensor((1 - w) * P[i0] + w * P[i1], device=dev, dtype=torch.float32)
            phys_step(qt)
            Dm = MON.update(s, A1, Z1, A1 & False)[0, :2]; minD = torch.minimum(minD, Dm)
            if wr and s % fr_every == 0: wr.append_data(frame())
        for _ in range(n_hold if wr else 0): wr.append_data(frame())
        if wr: wr.close()
        gmove = float((obj.data.root_pos_w[0] - g0).norm()) * 1000
        clr = {f"{g}~{b}": round(float(minD[gi, bi]) * 1000, 1) for gi, g in enumerate(("gripper", "arm")) for bi, b in enumerate(BN)}
        RES[tag] = dict(idx=k, min_clearance_mm=clr, touch_lt3mm=[kk for kk, v in clr.items() if v < 3.0], closest=min(clr, key=clr.get), contacts={f"{l} <-> {o}": round(v, 4) for (l, o), v in CONTACTS.items()}, gear_moved_mm=round(gmove, 1), 
                        duration_s=round(T_path, 2), start=P[0].round(3).tolist(), end=P[-1].round(3).tolist())
        print("PATH", k, tag, json.dumps(RES[tag]), flush=True)
    # positive control: put the gear between the open fingers at the last pose, 20 steps -> robot <-> Object contacts must appear
    CONTACTS.clear(); from isaaclab.utils.math import quat_apply  # noqa
    ee = e.scene["ee_frame"].data.target_pos_w[0, 0]
    obj.write_root_pose_to_sim(torch.cat([ee[None] + torch.tensor([[0, 0, -0.02]], device=dev), obj.data.root_quat_w[:1]], 1)); obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    for _ in range(20): phys_step(robot.data.joint_pos[0, AJ].clone())
    RES["_control_gear_in_gripper"] = {f"{l} <-> {o}": round(v, 4) for (l, o), v in CONTACTS.items()}
    print("CONTROL", json.dumps(RES["_control_gear_in_gripper"]), flush=True)
    json.dump(RES, open(D + "c4_contacts.json", "w"), indent=1)
sys.stdout.flush(); os._exit(0)
