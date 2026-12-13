"""VIDEO copy (11-26) of scripted_small3ax.py (= scripted_insert_3axle.py on Place-LowStart-Small-3Axle-V0): 4 envs, <= 300 steps,
2x2 tiled close-up of each env's small axle; overlay phase / gear z / xy / tilt / finger. --norender: same sim, no video.
Test-only overrides by env var: SEED, NO_AUTO (+ --release_z), RAMP (env opening ramp steps), MASS. Insertion logic unchanged.
3-AXLE variant (11-25): new base factory_gear_base_3axle_chamfer.usd at yaw 0, medium axle (0, 0.62); --target gear
inserted on its own axle with --seated gears already on theirs (free rigid bodies); logs finger / tooth / neighbour evidence.
(v8: --grip_target = finger target after the release, 0 open .. 0.8 closed) Scripted insertion test (no policy): from the low-start poses (gear held, z 0.46-0.55, xy within 2 cm of the peg),
closed-loop IK: phase A turn the gripper vertical + centre the gear over the peg at the start height, phase B lower to
P_pre (gear z 0.345), phase C push down to 0.295 (seat 0.300), phase D open the gripper and wait.
Feedback: desired EE = commanded EE + gain * (desired gear - measured gear), rate-limited; DLS IK seeded from the
last command (ur5_fk, verified 0.0 mm vs the sim EE frame)."""
import argparse, os, sys
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=63); p.add_argument("--vz", type=float, default=0.001)
p.add_argument("--maxxy", type=float, default=0.002); p.add_argument("--fk_dir", required=True); p.add_argument("--dx", type=float, default=0.0); p.add_argument("--nogear", action="store_true"); p.add_argument("--release_z", type=float, default=0.0); p.add_argument("--grip_target", type=float, default=0.0); p.add_argument("--open_steps", type=int, default=0); p.add_argument("--record_z", type=str, default=""); p.add_argument("--record_out", type=str, default=""); p.add_argument("--target", choices=["large", "medium", "small"], required=True); p.add_argument("--seated", nargs="*", default=[]); p.add_argument("--tag", default=""); p.add_argument("--out", default=""); p.add_argument("--steps", type=int, default=300); p.add_argument("--label", default=""); p.add_argument("--norender", action="store_true")
p.add_argument("--eye", type=float, nargs=3, default=[0.20, 0.54, 0.39]); p.add_argument("--lookat", type=float, nargs=3, default=[0.0355, 0.62, 0.335])
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = not a.norender
app = AppLauncher(a).app
import numpy as np, gymnasium as gym, torch
from isaaclab_tasks.utils import parse_env_cfg
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
sys.path.insert(0, a.fk_dir); from ur5_fk import fk_ee

ASSETS = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
AXW = {"large": -0.0555, "medium": 0.0, "small": 0.0355 + float(os.environ.get("SMALL_EXTRA", "0"))}  # SMALL_EXTRA: test-only wider medium-small spacing (needs BASE_USD built with it)  # world x of the axles (y 0.62); base origin x = -0.02025
GR = {"large": 0.031, "medium": 0.021, "small": 0.011}; HUB = {"large": 0.01875, "medium": 0.015, "small": 0.00875}; MASS = {"large": 0.026, "medium": 0.012, "small": float(os.environ.get("SMALL_MASS", "0.003"))}  # SMALL_MASS: diagnostic only
T = os.environ.get("TASK", "Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0"); N = a.n  # small3ax: the env's own gear / base / poses / release
cfg = parse_env_cfg(T, device="cuda:0", num_envs=N); cfg.seed = int(os.environ.get("SEED", "42"))
cfg.events.reset_held_low.params["band_frac"] = 0.0
for _c in vars(cfg.commands).values():
    if hasattr(_c, "debug_vis"): _c.debug_vis = False
cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat)
print("ENV gear", os.path.basename(cfg.scene.object.spawn.usd_path), cfg.scene.object.spawn.mass_props.mass, "finger_pos", cfg.events.reset_held_low.params["finger_pos"], "poses", os.path.basename(cfg.events.reset_held_low.params["poses_file"]), "auto", cfg.actions.gripper_action.auto_release, "ramp", cfg.actions.gripper_action.open_ramp_steps, "peg", cfg.actions.gripper_action.peg_xy)
if False:
    cfg.scene.object.spawn.usd_path = ASSETS + "factory_gear_small_centered.usd"; cfg.scene.object.spawn.mass_props.mass = MASS["small"]
    cfg.events.reset_held_low.params["finger_pos"] = 0.6; cfg.events.reset_held_low.params["poses_file"] = os.path.join(a.fk_dir, "small_start_poses.json")
print("BASE", cfg.scene.peg.spawn.usd_path, cfg.scene.peg.init_state.pos); print("BASE", cfg.scene.peg.spawn.usd_path, "small axle x", AXW["small"], "mass small", MASS["small"]); cfg.scene.peg.init_state.pos = (-0.02025, 0.62, 0.30); cfg.scene.peg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
for k in a.seated:
    sp = cfg.scene.object.spawn.replace(usd_path=ASSETS + f"factory_gear_{k}_centered.usd", mass_props=cfg.scene.object.spawn.mass_props.replace(mass=MASS[k]))
    setattr(cfg.scene, f"seated_{k}", cfg.scene.object.replace(prim_path="{ENV_REGEX_NS}/Seated_" + k, spawn=sp,
            init_state=cfg.scene.object.init_state.replace(pos=(AXW[k], 0.62, 0.3002), rot=(1.0, 0.0, 0.0, 0.0), lin_vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0))))
print("TARGET", a.target, "on axle x", AXW[a.target], "| SEATED", a.seated, "| task", T, "| object", os.path.basename(cfg.scene.object.spawn.usd_path), cfg.scene.object.spawn.mass_props.mass)
if os.environ.get("NO_AUTO"): cfg.actions.gripper_action.auto_release = False; cfg.actions.gripper_action.latch_grace_steps = 0; print("auto release OFF (scripted release at --release_z, env latch + env ramp)")
if os.environ.get("RAMP") is not None: cfg.actions.gripper_action.open_ramp_steps = int(os.environ["RAMP"]); print("env ramp override", os.environ["RAMP"])
if os.environ.get("MASS"): cfg.scene.object.spawn.mass_props.mass = float(os.environ["MASS"]); print("mass override", os.environ["MASS"])
if os.environ.get("BAND0"): cfg.events.reset_held_low.params["band_frac"] = 0.0
if os.environ.get("POSES"): cfg.events.reset_held_low.params["poses_file"] = os.environ["POSES"]; print("POSES", os.environ["POSES"])
if os.environ.get("PEG_USD"): cfg.scene.peg.spawn.usd_path = os.environ["PEG_USD"]; print("PEG", cfg.scene.peg.spawn.usd_path)
if os.environ.get("PEG_POS"): cfg.scene.peg.init_state.pos = tuple(float(v) for v in os.environ["PEG_POS"].split(",")); print("PEG_POS", cfg.scene.peg.init_state.pos)  # test-only override
env = gym.make(T, cfg=cfg, render_mode=None if a.norender else "rgb_array"); e = env.unwrapped; env.reset()
robot = e.scene["robot"]; obj = e.scene["object"]; o = e.scene.env_origins
PEG = np.array([AXW[a.target], 0.62]); Z_PRE, Z_PUSH, Z_SEAT = 0.345, 0.295, 0.300
DOWN = np.array([0, 0, -1.0])

def resid(q):
    p_, R = fk_ee(q); return np.r_[p_, R[:, 2]]
def ik(q, p_des, a_des, iters=6, lam=0.02):
    q = q.copy(); tgt = np.r_[p_des, a_des]
    for _ in range(iters):
        r = resid(q); err = tgt - r
        if np.linalg.norm(err) < 1e-5: break
        J = np.zeros((6, 6))
        for j in range(6):
            dq = np.zeros(6); dq[j] = 1e-5; J[:, j] = (resid(q + dq) - r) / 1e-5
        q += J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), err)
    return q

def gear_tilt(gq):
    return np.degrees(np.arccos(np.clip(1 - 2 * (gq[:, 1] ** 2 + gq[:, 2] ** 2), -1, 1)))

if a.nogear:
    far = torch.tensor([[-0.25, 0.85, 0.32]], device=e.device).repeat(N, 1) + o
    obj.write_root_pose_to_sim(torch.cat([far, obj.data.root_quat_w], 1)); obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=e.device))
def vg(qs):
    out = []
    for q in qs:
        p_, R = fk_ee(q); out.append(p_ + 0.013 * R[:, 2])
    return np.array(out)
d = e.action_manager.get_term("arm_action")._offset.cpu().numpy() * np.ones((N, 1)) if not isinstance(e.action_manager.get_term("arm_action")._offset, float) else robot.data.default_joint_pos[:, :6].cpu().numpy()
qcmd = robot.data.joint_pos[:, :6].cpu().numpy().copy()
g0 = vg(robot.data.joint_pos[:, :6].cpu().numpy()) if a.nogear else (obj.data.root_pos_w - o).cpu().numpy(); z0 = g0[:, 2].copy()
print("start gear z", np.round(np.percentile(z0, [0, 50, 100]), 3), "xy err max", np.linalg.norm(g0[:, :2] - PEG, axis=1).max().round(3))
from pxr import Usd, UsdGeom
import omni.usd
stage = omni.usd.get_context().get_stage(); xc = UsdGeom.XformCache(0); FB, FP = [], []
for bi, bn in enumerate(robot.body_names):
    if not any(k_ in bn for k_ in ("finger", "knuckle")): continue
    bpr = [p_ for p_ in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()) if p_.GetName() == bn]
    if not bpr: continue
    acc = []
    for p_ in Usd.PrimRange(bpr[0], Usd.TraverseInstanceProxies()):
        if p_.IsA(UsdGeom.Mesh):
            M = np.array(xc.ComputeRelativeTransform(p_, bpr[0])[0]); PP = np.array(UsdGeom.Mesh(p_).GetPointsAttr().Get(), float); acc.append(PP @ M[:3, :3] + M[3, :3])
    if acc: FB.append(bi); FP.append(torch.tensor(np.concatenate(acc)[::3], device=e.device, dtype=torch.float32))
print("finger bodies", [robot.body_names[b] for b in FB], [len(x) for x in FP])
def qmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).view(*q.shape[:-1], 3, 3)
SE = {k: e.scene[f"seated_{k}"] for k in a.seated}
def seated_state():
    out = {}
    for k, ob in SE.items():
        p_ = ob.data.root_pos_w - o; q_ = ob.data.root_quat_w
        out[k] = (p_, torch.rad2deg(torch.acos((1 - 2 * (q_[:, 1] ** 2 + q_[:, 2] ** 2)).clamp(-1, 1))))
    return out
def finger_clear():  # min over finger points of (radial distance to the seated gear axis - gear outline radius at that height); < 0 = inside
    res = {}
    if not SE: return res
    pts = []
    for b, P_ in zip(FB, FP):
        R_ = qmat(robot.data.body_quat_w[:, b]); pts.append(torch.einsum("nij,pj->npi", R_, P_) + robot.data.body_pos_w[:, b][:, None, :] - o[:, None, :])
    pts = torch.cat(pts, 1)
    for k, ob in SE.items():
        c_ = ob.data.root_pos_w - o; dz = pts[..., 2] - c_[:, None, 2]; rr = torch.norm(pts[..., :2] - c_[:, None, :2], dim=-1)
        rprof = torch.where((dz >= 0.005) & (dz < 0.0145), torch.full_like(dz, GR[k]), torch.where((dz >= 0.0145) & (dz <= 0.030), torch.full_like(dz, HUB[k]), torch.full_like(dz, -1.0)))
        res[k] = torch.where(rprof > 0, rr - rprof, torch.full_like(rr, 1.0)).amin(1)
    return res
FCL = {k: torch.full((N,), 1.0, device=e.device) for k in a.seated}; MOVED_T = {k: np.full(N, -1) for k in a.seated}; TOOTH = {k: torch.full((N,), 1.0, device=e.device) for k in a.seated}
if SE: print("seated at start", {k: (np.round((v[0][:, :3]).mean(0).cpu().numpy(), 4).tolist(), round(float(v[1].max()), 2)) for k, v in seated_state().items()})
zdes = z0.copy(); phase = np.zeros(N, int); zh = [[] for _ in range(N)]; t_rel = np.full(N, -1); stall = {}
gb = [k for k, nm in enumerate(robot.body_names) if any(x in nm for x in ('finger', 'knuckle', 'pad'))]
print('gripper bodies', [robot.body_names[k] for k in gb])  # 0 align, 1 descend to pre, 2 push, 3 release
reset_seen = np.zeros(N, bool); log = []
act = torch.zeros(N, e.action_manager.total_action_dim, device=e.device)
from PIL import Image as _Im
STEPS = a.steps; t_release = STEPS - 1; FR = []; FJ = None
print("START q per env", np.round(robot.data.joint_pos[:, :6].cpu().numpy(), 3).tolist())
REC_Z = [float(v) for v in a.record_z.split(",")] if a.record_z else []; REC = {}
ARM_SCALE = e.action_manager.get_term("arm_action").cfg.scale; print("ARM_SCALE", ARM_SCALE)
with torch.inference_mode():
    for t in range(STEPS):
        qm = robot.data.joint_pos[:, :6].cpu().numpy()
        g = vg(qm) if a.nogear else (obj.data.root_pos_w - o).cpu().numpy(); gq = obj.data.root_quat_w.cpu().numpy()
        if a.nogear: gq = np.tile([1.0, 0, 0, 0], (N, 1))
        xyerr = np.linalg.norm(g[:, :2] - PEG, axis=1)
        fing_z = (robot.data.body_pos_w[:, gb, 2] - o[:, 2:3]).min(1).values.cpu().numpy()
        for i in range(N):
            ee, R = fk_ee(qcmd[i]); ax = R[:, 2]
            ang = np.arccos(np.clip(ax @ DOWN, -1, 1))
            # rate-limited turn toward vertical (0.5 deg / step)
            if ang > 1e-4:
                k = min(1.0, np.radians(0.5) / ang); a_des = ax + k * (DOWN - ax); a_des /= np.linalg.norm(a_des)
            else:
                a_des = DOWN
            if phase[i] == 0:
                zdes[i] = max(0.46, zdes[i] - a.vz)
                if ang < np.radians(1.0) and xyerr[i] < a.maxxy: phase[i] = 1
            if phase[i] == 1:
                zdes[i] = max(Z_PRE, zdes[i] - a.vz)
                if zdes[i] <= Z_PRE and abs(g[i, 2] - Z_PRE) < 0.003 and xyerr[i] < a.maxxy: phase[i] = 2
            elif phase[i] == 2:
                for rz in REC_Z:
                    if (i, rz) not in REC and g[i, 2] <= rz and xyerr[i] < 0.001:
                        REC[(i, rz)] = dict(q=qm[i].tolist(), gear=g[i].tolist(), gear_quat=gq[i].tolist(), z_target=rz)
                zdes[i] = max(Z_PUSH, zdes[i] - a.vz / 2)
                zh[i].append(g[i, 2])
                if (len(zh[i]) > 30 and zh[i][-31] - g[i, 2] < 0.0005) or g[i, 2] <= a.release_z:
                    phase[i] = 3; t_rel[i] = t; stall[i] = dict(gz=g[i, 2], xy=xyerr[i], tilt=gear_tilt(gq[i:i+1])[0], fz=fing_z[i], eez=fk_ee(qcmd[i])[0][2], eez_m=fk_ee(qm[i])[0][2])
            gdes = np.array([PEG[0], PEG[1], zdes[i]])
            corr = 0.3 * (gdes - g[i]); n = np.linalg.norm(corr)
            if n > 0.002: corr *= 0.002 / n
            if phase[i] < 3:
                qcmd[i] = ik(qcmd[i], ee + corr, a_des)
        act[:, :6] = torch.tensor((qcmd - d) / ARM_SCALE, device=e.device, dtype=torch.float32)
        opening = (phase == 3) & ((a.open_steps <= 0) | (t - t_rel < a.open_steps))  # open_steps > 0: open only that many steps, then close again
        ramp = int(os.environ.get("OPEN_RAMP", "0"))  # test-only: >0 = finger target goes linearly from the grip (0.63) to grip_target over this many steps
        if ramp > 0:
            fr = np.clip((t - t_rel) / ramp, 0.0, 1.0); tgt = 0.63 + (a.grip_target - 0.63) * fr
            act[:, 6] = torch.tensor(np.where(opening, (tgt - 0.4) / 0.4, 2.0), device=e.device, dtype=torch.float32)
        else:
            act[:, 6] = torch.tensor(np.where(opening, (a.grip_target - 0.4) / 0.4, 2.0), device=e.device, dtype=torch.float32)  # target = 0.4 + 0.4 raw
        _, _, term, trunc, _ = env.step(act)
        if os.environ.get("FINGER_LOG"):
            gt = e.action_manager.get_term("gripper_action")
            if bool(gt._latched[0]) and (t - int(gt._latch_t[0])) <= 30:
                print(f"FLOG t {t} k {int(e.episode_length_buf[0]) - 1 - int(gt._latch_t[0])} target {float(gt._processed_actions[0, 0]):.4f} finger {float(robot.data.joint_pos[0, robot.find_joints('finger_joint')[0][0]]):.4f} gear z {float(obj.data.root_pos_w[0, 2] - o[0, 2]):.4f}", flush=True)
        if SE:
            st_ = seated_state(); fc = finger_clear(); held_ph = torch.tensor(phase < 3, device=e.device)
            gi = obj.data.root_pos_w - o
            for k in a.seated:
                FCL[k] = torch.where(held_ph, torch.minimum(FCL[k], fc[k]), FCL[k])
                cdist = torch.norm(gi[:, :2] - st_[k][0][:, :2], dim=1); zov = (gi[:, 2] - st_[k][0][:, 2]).abs() < 0.0095  # tooth rings at the same height
                TOOTH[k] = torch.where(zov, torch.minimum(TOOTH[k], cdist - GR[k] - GR[a.target]), TOOTH[k])
                mv = ((torch.norm(st_[k][0][:, :2] - torch.tensor([AXW[k], 0.62], device=e.device), dim=1) > 0.002) | (st_[k][0][:, 2] > 0.305) | (st_[k][1] > 5)).cpu().numpy()
                MOVED_T[k][(MOVED_T[k] < 0) & mv] = t
        reset_seen |= (term | trunc).cpu().numpy()
        if FJ is None: FJ = robot.find_joints("finger_joint")[0][0]
        fj = robot.data.joint_pos[:, FJ].cpu().numpy()
        if not a.norender:
            vc = e.viewport_camera_controller; tiles = []
            for i in range(N):
                vc.set_view_env_index(i); vc.update_view_location(eye=a.eye, lookat=a.lookat); e.sim.render(); e.sim.render()
                tiles.append((np.asarray(_Im.fromarray(e.render()).resize((640, 360))), i))
            gq2 = obj.data.root_quat_w.cpu().numpy(); g2 = (obj.data.root_pos_w - o).cpu().numpy()
            FR.append((t, tiles, g2, gear_tilt(gq2), phase.copy(), fj.copy()))
        log.append(dict(t=t, g=g, tilt=gear_tilt(gq), phase=phase.copy(), qerr=np.abs(qm - qcmd).max(1), ee_tilt=None))
        if t % 40 == 0 or t == STEPS - 1:
            ph = np.bincount(phase, minlength=4)
            print(f"t {t:3d} phase A/B/C/D {ph.tolist()} | gear z p10/50/90 {np.percentile(g[:, 2], [10, 50, 90]).round(3)} "
                  f"xy err p50/max {np.median(xyerr) * 1000:.1f}/{xyerr.max() * 1000:.1f} mm | gear tilt p50/max "
                  f"{np.median(gear_tilt(gq)):.1f}/{gear_tilt(gq).max():.1f} | track err max {np.degrees(np.abs(qm - qcmd).max()):.1f} deg "
                  f"| resets {reset_seen.sum()}", flush=True)
        if t == t_release - 1:
            pre = dict(g=g.copy(), tilt=gear_tilt(gq).copy(), xy=xyerr.copy())

if not a.norender:
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22); fbig = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    except Exception: font = fbig = ImageFont.load_default()
    wr = imageio.get_writer(a.out, fps=50, quality=8); PHN = ["align", "descend", "push", "RELEASED"]
    for t, tiles, g2, tl2, ph2, fj2 in FR:
        ims = []
        for fr, i in tiles:
            im = Image.fromarray(fr); dr = ImageDraw.Draw(im); xy_ = np.linalg.norm(g2[i, :2] - PEG) * 1000
            seated = (xy_ <= 2) and g2[i, 2] <= Z_SEAT + 0.010 and tl2[i] <= 10
            col = (120, 255, 120) if seated else ((255, 90, 90) if (ph2[i] == 3 and tl2[i] > 10) else (255, 255, 255))
            dr.text((10, 8), f"env {i}  {PHN[ph2[i]]}" + ("  SEATED" if seated else ""), fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            dr.text((10, 36), f"gear z {g2[i, 2]:.3f}  xy {xy_:.1f} mm  tilt {tl2[i]:.0f} deg  finger {fj2[i]:.2f}", fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            ims.append(np.asarray(im))
        top = np.concatenate(ims[:2], 1); bot = np.concatenate(ims[2:4], 1) if len(ims) >= 4 else np.zeros_like(top)
        full = Image.fromarray(np.concatenate([top, bot], 0)); dr = ImageDraw.Draw(full)
        dr.text((10, 694), f"{a.label}   step {t} ({t * 0.02:.2f} s)", fill=(255, 255, 0), font=fbig, stroke_width=2, stroke_fill=(0, 0, 0))
        wr.append_data(np.asarray(full))
    wr.close(); print("VIDEO", a.out, len(FR), "frames")
rm = e.reward_manager
print('EPISODE SUMS (per env mean):', {k: round(float(v.mean()), 2) for k, v in rm._episode_sums.items() if k in ('release_on_axle', 'inserted', 'insert_depth', 'peg_align', 'descend')})
print('PLACE_PRE cmd', e.command_manager.get_command('object_pose')[0, :3].tolist(), 'release params', rm.get_term_cfg('release_on_axle').params, 'weight', rm.get_term_cfg('release_on_axle').weight)
def verdict(g, tilt, xy, tag):
    ins = (xy <= 0.002) & (g[:, 2] <= Z_SEAT + 0.010) & (tilt <= 10.0)
    ins4 = (xy <= 0.004) & (g[:, 2] <= Z_SEAT + 0.010)
    ok = ~reset_seen
    print(f"{tag}: inserted (xy<=2mm, z<=0.310, tilt<=10) {ins[ok].sum()}/{ok.sum()} | xy<=4mm & z<=0.310 {ins4[ok].sum()} | "
          f"gear z p10/50/90 {np.percentile(g[ok, 2], [10, 50, 90]).round(4)} min {g[ok, 2].min():.4f} | xy p50/max "
          f"{np.median(xy[ok]) * 1000:.1f}/{xy[ok].max() * 1000:.1f} mm | tilt p50/max {np.median(tilt[ok]):.1f}/{tilt[ok].max():.1f}", flush=True)
    return ins
ins_held = verdict(pre["g"], pre["tilt"], pre["xy"], "BEFORE END (t 597)")
gl = log[-1]; xyl = np.linalg.norm(gl["g"][:, :2] - PEG, axis=1)
ins_rel = verdict(gl["g"], gl["tilt"], xyl, "END (t 598)")
# where did each env get stuck: lowest z reached while held, and phase reached
zmin = np.min([l["g"][:, 2] for l in log[:t_release]], axis=0)
print('STALL (released there):', len(stall), 'envs')
for i in sorted(stall):
    r = stall[i]; print(f'  env {i:2d} t {t_rel[i]} gear z {r["gz"]:.4f} xy {r["xy"]*1000:.1f} mm tilt {r["tilt"]:.1f} | lowest finger body z {r["fz"]:.4f} | EE z cmd {r["eez"]:.4f} meas {r["eez_m"]:.4f}')
print("per env (start z, start xy mm, lowest held z, final phase before release, inserted held/released):")
for i in range(N):
    print(f"  {i:2d} z0 {z0[i]:.3f} xy0 {np.linalg.norm(g0[i, :2] - PEG) * 1000:4.1f} zmin {zmin[i]:.4f} "
          f"phase {log[t_release - 1]['phase'][i]} ins {int(ins_held[i])}/{int(ins_rel[i])}{' RESET' if reset_seen[i] else ''}")
seat_ok = ins_rel & ~reset_seen
st_ = seated_state() if SE else {}
nb_ok = np.ones(N, bool)
for k in a.seated:
    p_, tl_ = st_[k]; ok_ = ((torch.norm(p_[:, :2] - torch.tensor([AXW[k], 0.62], device=e.device), dim=1) <= 0.002) & (p_[:, 2] <= 0.310) & (tl_ <= 10)).cpu().numpy(); nb_ok &= ok_
    fcl = FCL[k].cpu().numpy() * 1e3; tth = TOOTH[k].cpu().numpy() * 1e3; mt = MOVED_T[k]
    print(f"NEIGHBOUR {k}: still seated at end {ok_.sum()}/{N} | moved (>2 mm / >5 deg) while target held {((mt >= 0) & ((t_rel < 0) | (mt < t_rel))).sum()}, after release {((mt >= 0) & (t_rel >= 0) & (mt >= t_rel)).sum()} | "
          f"finger clearance to it while held min/p10/p50 {fcl.min():.1f}/{np.percentile(fcl, 10):.1f}/{np.median(fcl):.1f} mm (<0 in {(fcl < 0).sum()}) | tooth gap at same height min {tth.min():.1f} mm (<0 in {(tth < 0).sum()})")
both = seat_ok & nb_ok
print(f"RESULT {a.tag} target {a.target} seated {seat_ok.sum()}/{(~reset_seen).sum()} | target seated AND neighbours still seated {both.sum()}/{N} | resets {reset_seen.sum()}")
cause = {}
for i in range(N):
    if both[i]: continue
    c_ = []
    if any(FCL[k][i] < 0 for k in a.seated) or any((MOVED_T[k][i] >= 0) and (t_rel[i] < 0 or MOVED_T[k][i] < t_rel[i]) for k in a.seated): c_.append("finger")
    if any(TOOTH[k][i] < 0 for k in a.seated) or any((MOVED_T[k][i] >= 0) and t_rel[i] >= 0 and MOVED_T[k][i] >= t_rel[i] for k in a.seated): c_.append("tooth/after-release")
    if i in stall and stall[i]["gz"] > a.release_z + 0.002: c_.append("axle-height(stalled above release z)")
    if not c_: c_.append("other")
    cause["+".join(c_)] = cause.get("+".join(c_), 0) + 1
print("FAIL CAUSES", cause)
np.savez(a.out.replace(".mp4", ".npz") if a.out else os.path.join(a.fk_dir, "small3ax", f"vid_{a.tag}.npz"), g=np.stack([l["g"] for l in log]), tilt=np.stack([l["tilt"] for l in log]),
         phase=np.stack([l["phase"] for l in log]), z0=z0)
if a.record_out:
    import json; json.dump(list(REC.values()), open(a.record_out, "w")); print("RECORDED", len(REC), "poses ->", a.record_out)
sys.stdout.flush(); os._exit(0)
