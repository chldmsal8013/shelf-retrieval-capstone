"""PPT RENDER COPY (11-30) of experiments/shelf_diag/vgrasp.py: VG_TASK env var picks the task (default as before), renders
--show envs at 1920x1080 into <video>_env<i>.mp4 and saves all gear positions per step to <video>_traj.npy. Logic unchanged.
Scripted vertical grasp inside shelf 1 (11-27, test only). CarryFix env of the gear (same scene, gear, physics, reset
pose, gear spawn randomisation), 256 envs. Batched closed-loop DLS IK (UR5 DH, full orientation): gripper pointing
straight down with the reset-pose wrist yaw.
  0 approach: TCP to (gear x, gear y, gear root z + 0.10), <= 3 mm/step, fingers open
  1 descend : TCP to gear root z + H_GRASP (0.013 = the low-start grasp height), <= 1.5 mm/step; stops early when the
              gripper is within 4 mm of the shelf floor (monitor distance)
  2 close   : finger target 0.8 for 40 steps, arm held
  3 lift    : TCP up 0.15 m at <= 2 mm/step, then hold 30 steps
Measures: gear tilt before closing (knocked by the approach?), in-hand angle / gear tilt / finger at the end of closing,
held after the lift (gear within 5 cm of the EE and >= 10 cm above its start), in-hand angle after the lift; clearance of
robot points to the shelf-1 ceiling / walls / floor over the whole motion (shelf_monitor.py point clouds); IK residual
and soft-joint-limit hits. NO_CEIL=1 removes the shelf-1 ceiling (test-only scene edit)."""
import argparse, json, math, os, sys
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--gear", choices=["medium", "large", "small"], required=True)
p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--h_grasp", type=float, default=0.013); p.add_argument("--out", required=True)
p.add_argument("--video", default=""); p.add_argument("--show", type=int, nargs="*", default=[0]); p.add_argument("--eye", type=float, nargs=3, default=[0.15, -0.35, 0.75]); p.add_argument("--lookat", type=float, nargs=3, default=[0.78, 0.05, 0.2]); p.add_argument("--maxt", type=int, default=590)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = bool(a.video)
app = AppLauncher(a).app
import numpy as np, torch, gymnasium as gym  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from shelf_monitor import ShelfMonitor  # noqa

TASK = {"medium": "Isaac-ShelfRetrieval-Place-CarryFix-V0", "large": "Isaac-ShelfRetrieval-Place-CarryFix-Large-V0",
        "small": "Isaac-ShelfRetrieval-Place-CarryFix-Small-V0"}[a.gear]
TASK = os.environ.get("VG_TASK", TASK)
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.rewards.action_rate.weight = -0.005
NO_CEIL = bool(os.environ.get("NO_CEIL"))
if NO_CEIL: cfg.scene.shelf_ceiling = None
if a.video:
    for _c in vars(cfg.commands).values():
        if hasattr(_c, "debug_vis"): _c.debug_vis = False
    cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat); cfg.viewer.resolution = (1920, 1080)
env = gym.make(TASK, cfg=cfg, render_mode="rgb_array" if a.video else None); e = env.unwrapped
import imageio as _iio
WRS = {i: _iio.get_writer(f"{a.video}_env{i}.mp4", fps=50, codec="libx264", pixelformat="yuv420p", ffmpeg_params=["-crf", "12"]) for i in a.show} if a.video else {}
TRJ = []; PH = []
dev = e.device; N = e.num_envs
# 11-30 render-only option HIDE=<prim name,...> (e.g. ShelfRightWall): make these prims invisible in the shown envs (physics unchanged)
if os.environ.get("HIDE"):
    import omni.usd as _ou; from pxr import UsdGeom as _UG
    _st = _ou.get_context().get_stage()
    for _i in range(N):
        for _n in os.environ["HIDE"].split(","):
            _pr = _st.GetPrimAtPath(f"/World/envs/env_{_i}/{_n}")
            if _pr.IsValid(): _UG.Imageable(_pr).MakeInvisible()
robot, obj, eef, O = e.scene["robot"], e.scene["object"], e.scene["ee_frame"], e.scene.env_origins
arm = e.action_manager.get_term("arm_action"); SC = float(cfg.actions.arm_action.scale)
OFF = (arm._offset if torch.is_tensor(arm._offset) else robot.data.default_joint_pos)[:, :6].double()
lim = robot.data.soft_joint_pos_limits[:, :6]
FJ = robot.find_joints("finger_joint")[0][0]
print("TASK", TASK, "NO_CEIL", NO_CEIL, "scale", SC, "gear", os.path.basename(cfg.scene.object.spawn.usd_path), flush=True)
MON = ShelfMonitor(e, cfg); B = MON.box_names; IF = B.index("shelf_floor")

DH = torch.tensor([(0.089159, 0, math.pi / 2), (0, -0.425, 0), (0, -0.39225, 0), (0.10915, 0, math.pi / 2), (0.09465, 0, -math.pi / 2), (0.0823, 0, 0)], device=dev, dtype=torch.float64)
RZPI = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev, dtype=torch.float64))
def fk(q):
    Bq = q.shape[0]; Tm = RZPI.expand(Bq, 4, 4).clone()
    for j in range(6):
        d, a_, al = DH[j]; c, s = torch.cos(q[:, j]), torch.sin(q[:, j]); ca, sa = torch.cos(al), torch.sin(al)
        A = torch.zeros(Bq, 4, 4, device=dev, dtype=torch.float64)
        A[:, 0, 0] = c; A[:, 0, 1] = -s * ca; A[:, 0, 2] = s * sa; A[:, 0, 3] = a_ * c
        A[:, 1, 0] = s; A[:, 1, 1] = c * ca; A[:, 1, 2] = -c * sa; A[:, 1, 3] = a_ * s
        A[:, 2, 1] = sa; A[:, 2, 2] = ca; A[:, 2, 3] = d; A[:, 3, 3] = 1
        Tm = Tm @ A
    return Tm[:, :3, 3] + 0.13 * Tm[:, :3, 2], Tm[:, :3, :3]
def res9(q):
    p_, Rm = fk(q); return torch.cat([p_, Rm[:, :, 0], Rm[:, :, 2]], 1)
def ik(q, p_des, R_des, iters=8, lam=0.02):
    q = q.clone(); tgt = torch.cat([p_des, R_des[:, :, 0], R_des[:, :, 2]], 1); I9 = torch.eye(9, device=dev, dtype=torch.float64)
    for _ in range(iters):
        r = res9(q); err = tgt - r
        qq = q[:, None, :] + 1e-6 * torch.eye(6, device=dev, dtype=torch.float64)[None]
        J = ((res9(qq.reshape(-1, 6)).reshape(-1, 6, 9) - r[:, None, :]) / 1e-6).transpose(1, 2)
        q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + lam ** 2 * I9, err[..., None]))[..., 0]
    return q
def zax(q):
    w, x, y, z = q.unbind(-1); return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
def tilt_deg(q): return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def inhand_deg(): return torch.rad2deg(torch.acos((zax(obj.data.root_quat_w) * zax(eef.data.target_quat_w[:, 0, :])).sum(-1).abs().clamp(max=1)))

with torch.inference_mode():
    env.reset()
    for _ in range(5):  # let the gear settle on the floor, arm held at the reset pose
        act = torch.zeros(N, e.action_manager.total_action_dim, device=dev); act[:, 6] = -1.0; env.step(act)
    QC = robot.data.joint_pos[:, :6].double().clone(); _, R0 = fk(QC); R_des = R0.clone()
    R_des[:, :, 2] = torch.tensor([0, 0, -1.0], device=dev, dtype=torch.float64)  # straight down, keep the reset yaw
    x_ = R0[:, :, 0] - (R0[:, :, 0] * R_des[:, :, 2]).sum(-1, keepdim=True) * R_des[:, :, 2]; x_ = x_ / x_.norm(dim=-1, keepdim=True)
    R_des[:, :, 0] = x_; R_des[:, :, 1] = torch.cross(R_des[:, :, 2], x_, dim=-1)
    g0 = (obj.data.root_pos_w - O).clone(); tilt0 = tilt_deg(obj.data.root_quat_w)
    phase = torch.zeros(N, dtype=torch.long, device=dev); tph = torch.zeros(N, dtype=torch.long, device=dev)
    tgt = torch.zeros(N, 3, device=dev, dtype=torch.float64); z_close = torch.zeros(N, device=dev, dtype=torch.float64)
    pre_tilt = torch.full((N,), float("nan"), device=dev); ih_g = pre_tilt.clone(); tl_g = pre_tilt.clone(); fin_g = pre_tilt.clone(); d_g = pre_tilt.clone()
    ih_l = pre_tilt.clone(); held_l = torch.zeros(N, dtype=torch.bool, device=dev); done = held_l.clone(); floor_stop = held_l.clone()
    minD = torch.full((N, 3, len(B)), 9.0, device=dev); ik_err = torch.zeros(N, device=dev); lim_hit = held_l.clone(); trk = torch.zeros(N, device=dev)
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    for t in range(min(590, a.maxt)):  # < episode time-out (600)
        g = obj.data.root_pos_w - O; qm = robot.data.joint_pos[:, :6].double()
        pm, _ = fk(qm)
        gd = g.double()
        tgt = torch.where((phase == 0)[:, None], torch.cat([gd[:, :2], (g0[:, 2:3].double() + 0.10)], 1), tgt)
        tgt = torch.where((phase == 1)[:, None], torch.cat([tgt[:, :2], (g0[:, 2:3].double() + a.h_grasp)], 1), tgt)
        tgt = torch.where((phase == 3)[:, None], torch.cat([tgt[:, :2], (z_close + 0.15)[:, None]], 1), tgt)
        pc, _ = fk(QC); step = torch.where(phase == 0, 0.003, torch.where(phase == 1, 0.0015, 0.002)).double()[:, None]
        dv = tgt - pc; n_ = dv.norm(dim=1, keepdim=True); dv = torch.where(n_ > step, dv * step / n_.clamp(min=1e-9), dv)
        mv = (phase == 0) | (phase == 1) | (phase == 3)
        Qn = ik(QC, pc + dv, R_des)
        QC = torch.where(mv[:, None], Qn, QC)
        pc2, _ = fk(QC); ik_err = torch.maximum(ik_err, ((pc2 - (pc + dv)).norm(dim=1) * mv).float())
        lim_hit |= ((QC.float() < lim[..., 0]) | (QC.float() > lim[..., 1])).any(1)
        act = torch.zeros(N, e.action_manager.total_action_dim, device=dev)
        act[:, :6] = ((QC - OFF) / SC).float()
        act[:, 6] = torch.where(phase >= 2, 1.0, -1.0)
        _, _, ter, tru, _ = env.step(act)
        alive &= ~(ter | tru)
        TRJ.append((obj.data.root_pos_w - O).cpu().numpy()); PH.append(phase.cpu().numpy().copy())
        if a.video:
            vc = e.viewport_camera_controller
            for i in a.show:
                vc.set_view_env_index(i); vc.update_view_location(eye=a.eye, lookat=a.lookat); e.sim.render(); e.sim.render(); WRS[i].append_data(e.render())
        g = obj.data.root_pos_w - O; tph += 1
        lifted = torch.zeros(N, dtype=torch.bool, device=dev) | (phase >= 3)
        D = MON.update(t, alive, phase.clamp(max=3), lifted)
        minD = torch.where(alive[:, None, None], torch.minimum(minD, D), minD)
        trk = torch.where(phase <= 1, torch.maximum(trk, (robot.data.joint_pos[:, :6].double() - QC).abs().max(1).values.float()), trk)  # approach / descent only
        pm, _ = fk(robot.data.joint_pos[:, :6].double())
        # phase transitions
        # transitions use the target of the CURRENT phase and need >= 1 step in it (no same-step chaining)
        n0 = (phase == 0) & ((pc2 - tgt).norm(dim=1) < 0.002); phase[n0] = 1; tph[n0] = 0
        fl = D[:, 0, IF] < 0.004
        n1 = (phase == 1) & (tph >= 1) & (((pc2[:, 2] - (g0[:, 2].double() + a.h_grasp)).abs() < 0.001) | fl)
        floor_stop |= n1 & fl; pre_tilt[n1] = tilt_deg(obj.data.root_quat_w)[n1]; phase[n1] = 2; tph[n1] = 0
        n2 = (phase == 2) & (tph >= 40) & alive
        if n2.any():
            ih_g[n2] = inhand_deg()[n2]; tl_g[n2] = tilt_deg(obj.data.root_quat_w)[n2]; fin_g[n2] = robot.data.joint_pos[n2, FJ]
            d_g[n2] = (g - (eef.data.target_pos_w[:, 0, :] - O)).norm(dim=1)[n2]; z_close[n2] = pc2[n2, 2]
        phase[n2] = 3; tph[n2] = 0
        n3 = (phase == 3) & (tph >= 1) & ((pc2[:, 2] - (z_close + 0.15)).abs() < 0.003); phase[n3] = 4; tph[n3] = 0  # 3 mm: DLS IK settles up to ~2 mm short
        n4 = (phase == 4) & (tph >= 30) & ~done & alive
        if n4.any():
            eg = (g - (eef.data.target_pos_w[:, 0, :] - O)).norm(dim=1)
            held_l[n4] = ((eg < 0.05) & (g[:, 2] > g0[:, 2] + 0.10))[n4]; ih_l[n4] = inhand_deg()[n4]
        done |= n4
        if t % 100 == 0: print("t", t, "phase counts", torch.bincount(phase, minlength=5).tolist(), "alive", int(alive.sum()), flush=True)
        if (done | ~alive).all(): break
    ok = done  # measured before any termination (n4 requires alive)
    q_ = lambda x: [round(float(v), 1) for v in torch.nanquantile(x.float(), torch.tensor([0.1, 0.5, 0.9], device=dev))] if (~torch.isnan(x.float())).any() else "-"
    good = ok & held_l & (ih_l <= 15)
    md = lambda gi, name: [round(float(v) * 1000, 1) for v in torch.quantile(minD[:, gi, B.index(name)], torch.tensor([0.0, 0.1, 0.5], device=dev))]
    touch = lambda gi, name: int((minD[:, gi, B.index(name)] < 0.003).sum())
    r = dict(gear=a.gear, seed=a.seed, no_ceil=NO_CEIL, n=N, finished=int(done.sum()), alive=int(alive.sum()),
             held_after_lift=float((held_l & ok).float().mean()), held_and_inhand_le15=float(good.float().mean()),
             knocked_before_close_gt10deg=float(((pre_tilt - tilt0) > 10).float().mean()),
             tilt_before_close=q_(pre_tilt), inhand_at_close=q_(ih_g), tilt_at_close=q_(tl_g), finger_at_close=q_(fin_g),
             gear_ee_mm_at_close=q_(d_g * 1000), inhand_after_lift=q_(ih_l[held_l]), floor_stop=float(floor_stop.float().mean()),
             ik_pos_err_max_mm=round(float(ik_err.max()) * 1000, 2), joint_limit_hits=int(lim_hit.sum()), track_err_approach_deg_p50_max=[round(float(torch.rad2deg(trk.median())), 2), round(float(torch.rad2deg(trk.max())), 2)],
             gear_spawn_x=q_(g0[:, 0] * 1000), gear_spawn_y=q_(g0[:, 1] * 1000))
    # every env at the end, whatever phase the script reached (envs stuck a few mm short of the lift target included)
    eg_end = (g - (eef.data.target_pos_w[:, 0, :] - O)).norm(dim=1); held_end = (eg_end < 0.05) & (g[:, 2] > g0[:, 2] + 0.10) & alive
    st = (phase == 3)
    r.update(held_end_all=float(held_end.float().mean()), held_end_inhand_le15=float((held_end & (inhand_deg() <= 15)).float().mean()),
             stuck_in_lift=int(st.sum()), stuck_held=int((st & held_end).sum()), stuck_lift_short_mm=q_(((z_close + 0.15) - pm[:, 2]).masked_fill(~st, float("nan")) * 1000),
             stuck_spawn_x=q_((g0[:, 0] * 1000).masked_fill(~st, float("nan"))), stuck_spawn_y=q_((g0[:, 1] * 1000).masked_fill(~st, float("nan"))),
             inhand_end_held=q_(inhand_deg().masked_fill(~held_end, float("nan"))))
    for gi, gn in enumerate(("gripper", "arm")):
        for bx in ("shelf_ceiling", "shelf_left_wall", "shelf_right_wall", "shelf_back_wall", "shelf_floor"):
            if bx in B: r[f"clear_{gn}_{bx}_mm_min_p10_p50"] = md(gi, bx); r[f"touch_{gn}_{bx}_envs"] = touch(gi, bx)
    print("RESULT", json.dumps(r), flush=True)
    for w_ in WRS.values(): w_.close()
    np.save(f"{a.video or a.out}_traj.npy", np.stack(TRJ)); np.save(f"{a.video or a.out}_phase.npy", np.stack(PH))
    json.dump(r, open(a.out, "w"), indent=1)
sys.stdout.flush(); os._exit(0)
