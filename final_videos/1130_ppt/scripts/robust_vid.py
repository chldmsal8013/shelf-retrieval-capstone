"""PPT RENDER COPY (11-30) of experiments/insert_robustness/robust_eval.py: --video <prefix> renders --show envs at 1920x1080
for every episode into <prefix>_ep<k>_<ctrl>_t<tilt>_env<i>.mp4 (+ per-step seated / latched / tilt in _meta.npz). Logic unchanged.
Robustness test (11-27), evaluation only, no env/code change: scripted insertion vs RL insertion from each insertion
policy's own low-start env (normal starts, band_frac 0), under
  - in-hand gear tilt injected at t 0 (rotation of the gear about the finger-closing axis through the grip point), and
  - a fixed per-episode error of the axle position (magnitude r mm, random direction) in everything that uses it:
    policy observations (pre-insert command xy, peg_offset), the scripted controller's axle coordinate, and the env's
    auto-release gate (the gripper action term's _peg tensor is replaced at run time by a per-env copy).
Both controllers use the env's auto release (grace 18, xy < 4 mm, z 0.326-0.340, tilt < 10 deg; small: 0.5 s opening).
Scripted controller = the full-pipeline scripted insertion (pipeline_gear.py --after scripted), batched in torch: turn
the gripper so the GEAR axis is vertical (<= 1.5 deg/step), centre the gear over the (believed) axle, descend to root
z 0.333 only when centred (xy < 2 mm, tilt < 3 deg), else drift down to 0.40. It sees the gear pose exactly (as in the
pipeline); the policies see the gear position but not its orientation (their observation space).
Success = seated w.r.t. the TRUE axle (xy < 2 mm, root z < 0.310, tilt < 10 deg) on the last step before the time-out,
with no earlier termination. Same start poses / noise directions / tilt signs for every condition and controller
(torch / numpy reseeded before each episode)."""
import argparse, json, math, os, sys, time
os.environ["SHELF_PLACE_LOWSTART_BAND_FRAC"] = "0"
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--gear", choices=["medium", "large", "small"], required=True)
p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--tilts", type=float, nargs="*", default=[0, 10, 20, 30, 45, 60])
p.add_argument("--noises", type=float, nargs="*", default=[1, 2, 3, 5])  # mm; 0 is the tilt-0 run
p.add_argument("--ctrls", nargs="*", default=["scripted", "rl"]); p.add_argument("--out", required=True)
p.add_argument("--video", default=""); p.add_argument("--show", type=int, nargs="*", default=[0]); p.add_argument("--eye", type=float, nargs=3, default=[0.165, 0.52, 0.40]); p.add_argument("--lookat", type=float, nargs=3, default=[-0.0555, 0.62, 0.365]); p.add_argument("--steps", type=int, default=0)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = bool(a.video)
app = AppLauncher(a).app
import numpy as np, torch, gymnasium as gym  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa

R = os.path.expanduser("~/shelf_retrieval/logs/rsl_rl/shelf_retrieval_ur5/")
SPEC = {"medium": ("Isaac-ShelfRetrieval-Place-LowStart-V0", os.path.expanduser("~/locked_checkpoints/place_lowstart_medium_model_325/model_325.pt")),
        "large": ("Isaac-ShelfRetrieval-Place-LowStart-Large-3Axle-V0", R + "2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt"),
        "small": ("Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0", R + "2026-11-26_18-11-10_place_small3ax_scratch/model_200.pt")}
TASK, CKPT = SPEC[a.gear]
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.events.reset_held_low.params["band_frac"] = 0.0
if os.environ.get("REFRESH"): cfg.events.reset_held_low.params["refresh_contacts"] = True  # 11-28 env option (default off)
cfg.rewards.action_rate.weight = -0.005
if os.environ.get("STACK28"): cfg.sim.physx.gpu_collision_stack_size = max(cfg.sim.physx.gpu_collision_stack_size, 2**28)  # off by default: env as trained (medium overflows and drops contacts at 256 envs; with 2**28 model_325 tilt 0 seed 42: 93.0 % instead of 98.0 %)
if a.video:
    for _c in vars(cfg.commands).values():
        if hasattr(_c, "debug_vis"): _c.debug_vis = False
    cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat); cfg.viewer.resolution = (1920, 1080)
env = gym.make(TASK, cfg=cfg, render_mode="rgb_array" if a.video else None); e = env.unwrapped; dev = e.device; N = e.num_envs; T = int(e.max_episode_length)
robot, obj, eef, O = e.scene["robot"], e.scene["object"], e.scene["ee_frame"], e.scene.env_origins
arm, grip = e.action_manager.get_term("arm_action"), e.action_manager.get_term("gripper_action")
PEG = torch.tensor(cfg.actions.gripper_action.peg_xy, device=dev, dtype=torch.float32)
ARM_SCALE = float(cfg.actions.arm_action.scale)
OFF = arm._offset if torch.is_tensor(arm._offset) else torch.full((N, 6), float(arm._offset), device=dev)
OFF = OFF[:, :6].double()
om = e.observation_manager; names = om.active_terms["policy"]; dims = om.group_obs_term_dim["policy"]
sl, k0 = {}, 0
for n_, d_ in zip(names, dims):
    sl[n_] = slice(k0, k0 + int(np.prod(d_))); k0 += int(np.prod(d_))
print("TASK", TASK, "| ckpt", CKPT, "| N", N, "T", T, "| peg", PEG.tolist(), "| arm scale", ARM_SCALE, "| obs", {k: (v.start, v.stop) for k, v in sl.items()}, flush=True)
assert k0 == 43 and sl["peg_offset"] == slice(41, 43), "unexpected obs layout"
CMD = sl["target_object_position"].start  # pre-insert command (pos xyz, quat), robot base = env origin, no rotation
sd = torch.load(CKPT, map_location=dev, weights_only=False)["actor_state_dict"]
actor = torch.nn.Sequential(torch.nn.Linear(43, 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(),
                            torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, 7)).to(dev)
actor.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")}); actor.eval()
# pads: the two inner finger bodies (closing axis = left - right)
bn = robot.body_names
padL = [i for i, n_ in enumerate(bn) if "left" in n_ and "inner_finger" in n_ and "pad" in n_] or [i for i, n_ in enumerate(bn) if "left_inner_finger" in n_]
padR = [i for i, n_ in enumerate(bn) if "right" in n_ and "inner_finger" in n_ and "pad" in n_] or [i for i, n_ in enumerate(bn) if "right_inner_finger" in n_]
print("pad bodies", [bn[i] for i in padL], [bn[i] for i in padR], flush=True)
padL, padR = padL[-1], padR[-1]

# ---------------- batched UR5 FK / IK (same DH as scripts/pipeline/ur5_fk.py) ----------------
DH = torch.tensor([(0.089159, 0, math.pi / 2), (0, -0.425, 0), (0, -0.39225, 0), (0.10915, 0, math.pi / 2), (0.09465, 0, -math.pi / 2), (0.0823, 0, 0)], device=dev, dtype=torch.float64)
RZPI = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev, dtype=torch.float64))
def fk(q):  # q (B, 6) -> EE pos (B, 3) (0.13 m along the flange z), R (B, 3, 3)
    B = q.shape[0]; Tm = RZPI.expand(B, 4, 4).clone()
    for j in range(6):
        d, a_, al = DH[j]; c, s = torch.cos(q[:, j]), torch.sin(q[:, j]); ca, sa = torch.cos(al), torch.sin(al)
        A = torch.zeros(B, 4, 4, device=dev, dtype=torch.float64)
        A[:, 0, 0] = c; A[:, 0, 1] = -s * ca; A[:, 0, 2] = s * sa; A[:, 0, 3] = a_ * c
        A[:, 1, 0] = s; A[:, 1, 1] = c * ca; A[:, 1, 2] = -c * sa; A[:, 1, 3] = a_ * s
        A[:, 2, 1] = sa; A[:, 2, 2] = ca; A[:, 2, 3] = d; A[:, 3, 3] = 1
        Tm = Tm @ A
    return Tm[:, :3, 3] + 0.13 * Tm[:, :3, 2], Tm[:, :3, :3]
def res9(q):
    p_, Rm = fk(q); return torch.cat([p_, Rm[:, :, 0], Rm[:, :, 2]], 1)
def ik(q, p_des, R_des, iters=6, lam=0.02):
    q = q.clone(); tgt = torch.cat([p_des, R_des[:, :, 0], R_des[:, :, 2]], 1); I9 = torch.eye(9, device=dev, dtype=torch.float64)
    for _ in range(iters):
        r = res9(q); err = tgt - r
        qq = q[:, None, :] + 1e-6 * torch.eye(6, device=dev, dtype=torch.float64)[None]
        J = ((res9(qq.reshape(-1, 6)).reshape(-1, 6, 9) - r[:, None, :]) / 1e-6).transpose(1, 2)  # (B, 9, 6)
        q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + lam ** 2 * I9, err[..., None]))[..., 0]
    return q
def rodrigues(k, th):  # k (B,3) unit, th (B,)
    K = torch.zeros(k.shape[0], 3, 3, device=k.device, dtype=k.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    I = torch.eye(3, device=k.device, dtype=k.dtype).expand_as(K)
    return I + torch.sin(th)[:, None, None] * K + (1 - torch.cos(th))[:, None, None] * K @ K
def zax(q):
    w, x, y, z = q.unbind(-1); return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
def tilt_deg(q):
    return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def inhand_deg():
    return torch.rad2deg(torch.acos((zax(obj.data.root_quat_w) * zax(eef.data.target_quat_w[:, 0, :])).sum(-1).abs().clamp(max=1)))
def qmul(a_, b_):
    w1, x1, y1, z1 = a_.unbind(-1); w2, x2, y2, z2 = b_.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)

def inject_tilt(deg, sign):
    if deg == 0: return
    g = obj.data.root_pos_w.clone(); q = obj.data.root_quat_w.clone(); ag = zax(q)
    pl, pr = robot.data.body_pos_w[:, padL], robot.data.body_pos_w[:, padR]; M = eef.data.target_pos_w[:, 0, :]  # EE point = grip height (finger body origins are at the knuckles, ~115 mm up)
    P = g + ((M - g) * ag).sum(-1, keepdim=True) * ag                       # gear axis point at the pad height
    k = pl - pr; k = k - (k * ag).sum(-1, keepdim=True) * ag; k = k / k.norm(dim=-1, keepdim=True)
    th = torch.full((N,), math.radians(deg), device=dev) * sign
    Rm = rodrigues(k, th); g2 = P + (Rm @ (g - P)[..., None])[..., 0]
    dq = torch.cat([torch.cos(th / 2)[:, None], torch.sin(th / 2)[:, None] * k], 1); q2 = qmul(dq, q)
    obj.write_root_pose_to_sim(torch.cat([g2, q2], 1)); obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))

def episode(ctrl, tilt, noise_mm):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    TR = os.environ.get("TRANSITION")  # test only (11-28 reset carry-over): what happens between episodes
    if TR == "open" and EPN[0] > 0:  # open the gripper and hold the arm for 30 steps so the gear leaves the fingers
        for _ in range(30):
            ac = torch.zeros(N, e.action_manager.total_action_dim, device=dev)
            ac[:, :6] = ((robot.data.joint_pos[:, :6].double() - OFF) / ARM_SCALE).float(); ac[:, 6] = -1.0
            e.step(ac)
    if TR == "far" and EPN[0] > 0:  # move the gear 1 m up, out of every contact, for one physics step
        gp = torch.cat([obj.data.root_pos_w + torch.tensor([0, 0, 1.0], device=dev), obj.data.root_quat_w], 1)
        obj.write_root_pose_to_sim(gp); obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
        e.scene.write_data_to_sim(); e.sim.step(render=False); e.scene.update(dt=e.physics_dt)
    obs, _ = e.reset()
    if TR == "rewrite" and EPN[0] > 0:  # one physics step, then write the same start state again
        jp = robot.data.joint_pos.clone(); gp = torch.cat([obj.data.root_pos_w, obj.data.root_quat_w], 1).clone()
        e.sim.step(render=False); e.scene.update(dt=e.physics_dt)
        robot.write_joint_state_to_sim(jp, torch.zeros_like(jp)); robot.set_joint_position_target(jp)
        obj.write_root_pose_to_sim(gp); obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
        e.scene.write_data_to_sim(); e.sim.forward(); e.scene.update(dt=0.0)
    EPN[0] += 1
    rng = np.random.default_rng(a.seed + 1)
    phi = torch.tensor(rng.uniform(0, 2 * np.pi, N), device=dev, dtype=torch.float32)
    sign = torch.tensor(np.where(rng.random(N) < 0.5, -1.0, 1.0), device=dev, dtype=torch.float32)
    if os.environ.get("TILT_SIGN"): sign = torch.full((N,), float(os.environ["TILT_SIGN"]), device=dev)  # test: one tilt direction for all envs
    delta = (noise_mm * 1e-3) * torch.stack([torch.cos(phi), torch.sin(phi)], 1)  # believed axle = true + delta
    peg_b = PEG[None] + delta
    grip._peg = peg_b.clone()  # env auto-release gate uses the believed axle
    if os.environ.get("DIAG"):
        Ee = eef.data.target_pos_w[:, 0, :]; gg = obj.data.root_pos_w; ag = zax(obj.data.root_quat_w); ae = zax(eef.data.target_quat_w[:, 0, :])
        for i in range(2):
            print("DIAG pre env", i, "gear-EE mm", ((gg[i] - Ee[i]) * 1e3).tolist(), "padL-EE", ((robot.data.body_pos_w[i, padL] - Ee[i]) * 1e3).tolist(),
                  "padR-EE", ((robot.data.body_pos_w[i, padR] - Ee[i]) * 1e3).tolist(), "gear axis", ag[i].tolist(), "EE axis", ae[i].tolist(), flush=True)
    inject_tilt(tilt, sign)
    if os.environ.get("DIAG"):
        for i in range(2): print("DIAG post env", i, "gear-EE mm", ((obj.data.root_pos_w[i] - eef.data.target_pos_w[i, 0, :]) * 1e3).tolist(), flush=True)
    obs = om.compute(); o = obs["policy"]
    alive = torch.ones(N, dtype=torch.bool, device=dev); succ = torch.zeros_like(alive); term_k = torch.zeros(N, dtype=torch.long, device=dev)
    rel = torch.zeros_like(alive); ih5 = torch.full((N,), float("nan"), device=dev); tl5 = ih5.clone(); held5 = alive.clone()
    QC = robot.data.joint_pos[:, :6].double().clone(); act = torch.zeros(N, e.action_manager.total_action_dim, device=dev)
    import imageio as _iio
    WRS = {i: _iio.get_writer(f"{a.video}_ep{EPN[0]}_{ctrl}_t{int(tilt)}_env{i}.mp4", fps=50, codec="libx264", pixelformat="yuv420p", ffmpeg_params=["-crf", "12"]) for i in a.show} if a.video else {}
    MET = []
    with torch.inference_mode():
        for t in range(a.steps or T):
            g = obj.data.root_pos_w - O; gq = obj.data.root_quat_w; tl = tilt_deg(gq)
            if ctrl == "rl":
                oi = o.clone(); oi[:, CMD:CMD + 2] += delta
                oi[:, 41:43] = torch.clamp((g[:, :2] - peg_b) * 100.0, -5.0, 5.0)
                act[:] = actor(oi)
            else:
                qm = robot.data.joint_pos[:, :6].double()
                pe, Re = fk(qm); gz = zax(gq).double(); gm = g.double()
                U = (Re.transpose(1, 2) @ gz[..., None])[..., 0]; OE = (Re.transpose(1, 2) @ (gm - pe)[..., None])[..., 0]  # gear axis / centre in the EE frame (measured)
                pc, Rc = fk(QC); ax = (Rc @ U[..., None])[..., 0]
                ang = torch.acos(ax[:, 2].clamp(-1, 1)); kx = torch.cross(ax, torch.tensor([0, 0, 1.0], device=dev, dtype=torch.float64).expand_as(ax), dim=1)
                kn = kx.norm(dim=1, keepdim=True); kx = torch.where(kn > 1e-8, kx / kn.clamp(min=1e-12), torch.tensor([1.0, 0, 0], device=dev, dtype=torch.float64).expand_as(kx))
                Rd = rodrigues(kx, torch.minimum(ang, torch.full_like(ang, math.radians(1.5)))) @ Rc
                xyb = (gm[:, :2] - peg_b.double()).norm(dim=1)
                zt = torch.where((xyb < 0.002) & (tl.double() < 3.0), torch.full_like(xyb, 0.333), torch.clamp(gm[:, 2] - 0.001, min=0.40))
                gd = torch.cat([peg_b.double(), zt[:, None]], 1); corr = 0.3 * (gd - gm)
                cap = torch.where(gm[:, 2] > 0.40, 0.002, 0.001)[:, None]; n_ = corr.norm(dim=1, keepdim=True)
                corr = torch.where(n_ > cap, corr * cap / n_.clamp(min=1e-12), corr)
                QC = ik(QC, pc + (Rc @ OE[..., None])[..., 0] + corr - (Rd @ OE[..., None])[..., 0], Rd)
                act[:, :6] = ((QC - OFF) / ARM_SCALE).float(); act[:, 6] = 1.0
            obs, _, ter, tru, _ = e.step(act); o = obs["policy"]
            if os.environ.get("OBSCHK") and t in (0, 1, 5, 20, 60):
                key = (ctrl, tilt, noise_mm, t); snap = torch.cat([o, (obj.data.root_pos_w - O), obj.data.root_quat_w, robot.data.joint_pos, robot.data.joint_vel], 1).clone()
                ref = OBSREF.get(key[:1] + key[1:])
                if ref is None: OBSREF[key] = snap
                else:
                    dd = (snap - ref).abs()
                    print("OBSCHK", key, "obs max diff by slice", {n: round(float(dd[:, a_:b_].max()), 5) for n, a_, b_ in (("jpos", 0, 12), ("jvel", 12, 24), ("objpos", 24, 27), ("cmd", 27, 34), ("act", 34, 41), ("pegoff", 41, 43), ("gear_w", 43, 50), ("q_all", 50, 50 + robot.data.joint_pos.shape[1]))},
                          "envs differing >1e-3 in jpos", int((dd[:, 0:12].max(1).values > 1e-3).sum()), flush=True)
            done = (ter | tru) & alive
            if done.any():
                tm = e.termination_manager
                term_k[done & tm.get_term("object_dropping")] = 2; term_k[done & tm.get_term("robot_blowup")] = 3; term_k[done & tm.get_term("time_out")] = 1
            alive_now = alive & ~done
            g = obj.data.root_pos_w - O; tl = tilt_deg(obj.data.root_quat_w); xy = (g[:, :2] - PEG).norm(dim=1)
            seat = (xy < 0.002) & (g[:, 2] < 0.310) & (tl < 10.0)
            succ = torch.where(alive_now, seat, succ); rel |= alive_now & grip._latched
            if os.environ.get("DIAG") and t in (0, 1, 4, 20):
                print("DIAG t", t, "gear-EE mm env0/1", ((obj.data.root_pos_w[:2] - eef.data.target_pos_w[:2, 0, :]) * 1e3).round().tolist(), "inhand", inhand_deg()[:2].tolist(), flush=True)
            if t == 4:
                ih5 = inhand_deg(); tl5 = tl.clone(); held5 = ((g - (eef.data.target_pos_w[:, 0, :] - O)).norm(dim=1) < 0.05) & alive_now
            alive = alive_now
            if a.video:
                vc = e.viewport_camera_controller
                for i in a.show:
                    vc.set_view_env_index(i); vc.update_view_location(eye=a.eye, lookat=a.lookat); e.sim.render(); e.sim.render(); WRS[i].append_data(e.render())
                MET.append(np.stack([seat[a.show].cpu().numpy(), grip._latched[a.show].cpu().numpy(), tl[a.show].cpu().numpy(), alive[a.show].cpu().numpy()], 1))
    for w_ in WRS.values(): w_.close()
    if a.video: np.save(f"{a.video}_ep{EPN[0]}_{ctrl}_t{int(tilt)}_meta.npy", np.stack(MET))
    ok = succ & (term_k == 1)
    grip._peg = PEG.clone()
    q_ = lambda x: [round(float(v), 1) for v in torch.nanquantile(x.float(), torch.tensor([0.1, 0.5, 0.9], device=dev))]
    r = dict(gear=a.gear, seed=a.seed, ctrl=ctrl, tilt=tilt, noise_mm=noise_mm, n=N, success=float(ok.float().mean()),
             released=float(rel.float().mean()), dropped=float((term_k == 2).float().mean()), blowup=float((term_k == 3).float().mean()),
             inhand_t5_p10_50_90=q_(ih5), tilt_t5_p10_50_90=q_(tl5), held_t5=float(held5.float().mean()))
    print("RESULT", json.dumps(r), flush=True); return r

OBSREF = {}; EPN = [0]
out = []
conds = [(tv, 0.0) for tv in a.tilts] + [(0.0, nv) for nv in a.noises]
t0 = time.time()
for ctrl in a.ctrls:
    for tv, nv in conds:
        with torch.inference_mode():
            out.append(episode(ctrl, tv, nv))
        json.dump(out, open(a.out, "w"), indent=1)
print("DONE", len(out), "episodes in", round(time.time() - t0), "s", flush=True)
sys.stdout.flush(); os._exit(0)
