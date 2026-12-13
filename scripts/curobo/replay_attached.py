"""Step D (11-30): replay the gear-attached cuRobo plan (out/plan_attached.json "gear_attached") in Isaac Lab with the large gear
physically held. Scene = grip_probe.py (Place-CarryFix-Large-V0, 3-axle base at the cuRobo world position, 1 env).
Grip: arm teleported to the start pose, gear put upright in the open hand (root 13 mm below the EE point), held there while the
gripper closes (40 steps), released, 60 settle steps. Replay: the planned joint path is sent as the env's arm targets (PD drives,
no teleport) at env-step rate (50 Hz), time-scaled by --speed, then 1 s hold. Per step: ShelfMonitor distances (render-mesh
points of gripper / arm / gear to every shelf box and the 3-axle base AABB), gear-EE distance, in-hand angle, gear tilt, joint
tracking error. Gear lost = gear-EE > 30 mm. Video: raw 1920x1080 50 fps of the shown run.
usage: python replay_attached.py --speeds 1.0 0.5 [--video_speed 1.0]"""
import argparse, json, math, os, sys
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--speeds", type=float, nargs="*", default=[1.0, 0.5]); p.add_argument("--video_speed", type=float, default=1.0)
p.add_argument("--eye", type=float, nargs=3, default=[-0.45, -0.75, 0.95]); p.add_argument("--lookat", type=float, nargs=3, default=[0.30, 0.30, 0.38])
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np, torch, gymnasium as gym, imageio  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5 import joint_pos_env_cfg as JC  # noqa
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out")
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/experiments/shelf_diag")); from shelf_monitor import ShelfMonitor  # noqa
PL = json.load(open(os.path.join(OUT, "plan_attached.json"))); P = np.array(PL["traj"]["gear_attached"]); DT = PL["dt"]; START = PL["start"]
TASK = "Isaac-ShelfRetrieval-Place-CarryFix-Large-V0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1); cfg.seed = 42; cfg.episode_length_s = 1000.0
cfg.scene.peg.spawn.usd_path = os.path.abspath(JC.PLACE_3AX_BASE_USD); cfg.scene.peg.init_state.pos = JC.PLACE_3AX_BASE_POS; cfg.scene.peg.init_state.rot = (1.0, 0, 0, 0)
cfg.rewards.action_rate.weight = -0.005
for _c in vars(cfg.commands).values():
    if hasattr(_c, "debug_vis"): _c.debug_vis = False
cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat); cfg.viewer.resolution = (1920, 1080)
env = gym.make(TASK, cfg=cfg, render_mode="rgb_array"); e = env.unwrapped; dev = e.device; env.reset()
robot, obj, eef = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
arm = e.action_manager.get_term("arm_action"); SC = float(cfg.actions.arm_action.scale)
OFF = (arm._offset if torch.is_tensor(arm._offset) else robot.data.default_joint_pos)[:, :6].double()
MON = ShelfMonitor(e, cfg); BN = MON.box_names; A1 = torch.ones(1, dtype=torch.bool, device=dev); Z1 = torch.zeros(1, dtype=torch.long, device=dev)
vc = e.viewport_camera_controller
def zax(q):
    w, x, y, z = q.unbind(-1); return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
def frame(): vc.update_view_location(eye=a.eye, lookat=a.lookat); e.sim.render(); e.sim.render(); return e.render()
def step(q6, grip, gear_pose=None):
    if gear_pose is not None: obj.write_root_pose_to_sim(gear_pose); obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    act = torch.zeros(1, e.action_manager.total_action_dim, device=dev); act[:, :6] = ((torch.as_tensor(q6, device=dev, dtype=torch.float64)[None] - OFF) / SC).float(); act[:, 6] = grip
    e.step(act)
def state():
    ee = eef.data.target_pos_w[0, 0]; g = obj.data.root_pos_w[0]; gq = obj.data.root_quat_w
    ih = float(torch.rad2deg(torch.acos((zax(gq) * zax(eef.data.target_quat_w[:, 0, :])).sum(-1).abs().clamp(max=1)))[0])
    tl = float(torch.rad2deg(torch.acos((1 - 2 * (gq[:, 1] ** 2 + gq[:, 2] ** 2)).clamp(-1, 1)))[0])
    return float((g - ee).norm()) * 1000, ih, tl
RES = {}
with torch.inference_mode():
    for sp in a.speeds:
        rec = sp == a.video_speed; FR = []
        jp = robot.data.default_joint_pos.clone(); jp[0, :6] = torch.tensor(START, device=dev); robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        for _ in range(15): step(START, -1.0)
        ee = eef.data.target_pos_w[:, 0, :].clone()
        gp = torch.cat([ee - torch.tensor([[0, 0, 0.013]], device=dev), torch.tensor([[1.0, 0, 0, 0]], device=dev)], 1)
        for _ in range(40): step(START, 1.0, gp)
        for k in range(60):
            step(START, 1.0)
            if rec and k >= 35: FR.append(frame())
        d0, ih0, tl0 = state()
        T_plan = (len(P) - 1) * DT / sp; n = int(math.ceil(T_plan / 0.02)) + 50
        minD = torch.full((3, len(BN)), 9.0, device=dev); dmax = d0; ihmax = ih0; tlmax = tl0; trk = 0.0; lost_t = None; LOG = []
        for s in range(n):
            tt = min(s * 0.02 * sp / DT, len(P) - 1); i0 = int(math.floor(tt)); i1 = min(i0 + 1, len(P) - 1); w = tt - i0
            q = (1 - w) * P[i0] + w * P[i1]; step(q.tolist(), 1.0)
            D = MON.update(s, A1, Z1, A1)[0]; minD = torch.minimum(minD, D)
            dg, ih, tl = state(); dmax = max(dmax, dg); ihmax = max(ihmax, ih); tlmax = max(tlmax, tl)
            trk = max(trk, float((robot.data.joint_pos[0, :6].double().cpu().numpy() - q).__abs__().max()))
            if lost_t is None and dg > 30: lost_t = s * 0.02
            LOG.append([s * 0.02, dg, ih, tl] + [float(D[g_].min()) * 1000 for g_ in range(3)])
            if rec: FR.append(frame())
        d1, ih1, tl1 = state()
        clr = {f"{g}~{b}": round(float(minD[gi, bi]) * 1000, 1) for gi, g in enumerate(("gripper", "arm", "gear")) for bi, b in enumerate(BN)}
        r = dict(speed=sp, path_s=round(T_plan, 2), grip_before=dict(gear_ee_mm=round(d0, 1), inhand_deg=round(ih0, 2), tilt_deg=round(tl0, 2)),
                 after=dict(gear_ee_mm=round(d1, 1), inhand_deg=round(ih1, 2), tilt_deg=round(tl1, 2)), max_gear_ee_mm=round(dmax, 1), max_inhand_deg=round(ihmax, 2),
                 max_tilt_deg=round(tlmax, 2), gear_lost_at_s=lost_t, max_joint_track_err_rad=round(trk, 3),
                 min_clear_mm={g: min(((k_, v) for k_, v in clr.items() if k_.startswith(g + "~")), key=lambda x: x[1]) for g in ("gripper", "arm", "gear")},
                 touch_lt3mm=[k_ for k_, v in clr.items() if v < 3.0], all_clear_mm=clr)
        RES[f"speed_{sp}"] = r; print("REPLAY", json.dumps({k: v for k, v in r.items() if k != "all_clear_mm"}), flush=True)
        np.save(os.path.join(OUT, f"replay_log_speed{sp}.npy"), np.array(LOG))
        if rec:
            w_ = imageio.get_writer(os.path.join(OUT, f"replay_raw_speed{sp}.mp4"), fps=50, codec="libx264", pixelformat="yuv420p", ffmpeg_params=["-crf", "14"])
            for f in FR: w_.append_data(f)
            w_.close(); print("VIDEO", len(FR), "frames", flush=True)
        for _ in range(20): step(P[-1].tolist(), -1.0)  # open, next run starts fresh
    json.dump(RES, open(os.path.join(OUT, "replay_attached.json"), "w"), indent=1)
sys.stdout.flush(); os._exit(0)
