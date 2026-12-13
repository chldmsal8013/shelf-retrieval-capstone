"""Step A of the gear-attached cuRobo demo (11-30, test only, no env/code change).
In Isaac Lab (Place-CarryFix-Large-V0 scene, 3-axle base at PLACE_3AX_BASE_POS = the cuRobo world, 1 env):
  1. start pose by DLS IK (UR5 DH, same as vgrasp.py): EE point at START_EE, gripper pointing straight down, reset yaw
     -> gear lifted out of the shelf-1 opening (x < 0.55).
  2. put the large gear in the open hand, upright (in-hand tilt 0), root 13 mm below the EE point (the low-start grasp
     geometry), hold it there while the gripper closes (env gripper action +1, 40 steps), then let it go and settle 60 steps.
  3. record: finger joint values, every robot body pose relative to wrist_3_link (closed-gripper geometry for the URDF),
     gear pose relative to the EE frame (actual grasp), in-hand angle, gear held?, and the gear render mesh (OBJ, gear frame).
Writes scripts/curobo/out/grip_probe.json, gear_large.obj."""
import argparse, json, math, os, sys
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True
app = AppLauncher(a).app
import numpy as np, torch, gymnasium as gym  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5 import joint_pos_env_cfg as JC  # noqa
from pxr import Usd, UsdGeom  # noqa
import omni.usd  # noqa

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)
START_EE = [0.42, 0.0, 0.45]
TASK = "Isaac-ShelfRetrieval-Place-CarryFix-Large-V0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1); cfg.seed = 42; cfg.episode_length_s = 1000.0
cfg.scene.peg.spawn.usd_path = os.path.abspath(JC.PLACE_3AX_BASE_USD); cfg.scene.peg.init_state.pos = JC.PLACE_3AX_BASE_POS; cfg.scene.peg.init_state.rot = (1.0, 0, 0, 0)
cfg.rewards.action_rate.weight = -0.005
# 12-03 option GRIP_GEAR=medium|small (default large, unchanged): that gear in the hand (USD + mass as GEAR_VARIANTS);
# outputs grip_probe_<gear>.json / gear_<gear>.obj (the large outputs keep their names)
GRIP_GEAR = os.environ.get("GRIP_GEAR", "large"); SUF = "" if GRIP_GEAR == "large" else "_" + GRIP_GEAR
if GRIP_GEAR != "large":
    cfg.scene.object.spawn.usd_path = os.path.abspath(JC.GEAR_VARIANTS[GRIP_GEAR]["usd"]); cfg.scene.object.spawn.mass_props.mass = JC.GEAR_VARIANTS[GRIP_GEAR]["mass"]
env = gym.make(TASK, cfg=cfg); e = env.unwrapped; dev = e.device; env.reset()
robot, obj, eef, O = e.scene["robot"], e.scene["object"], e.scene["ee_frame"], e.scene.env_origins
arm = e.action_manager.get_term("arm_action"); SC = float(cfg.actions.arm_action.scale)
OFF = (arm._offset if torch.is_tensor(arm._offset) else robot.data.default_joint_pos)[:, :6].double()
names = robot.joint_names; AJ = list(range(6)); assert names[:6][0] == "shoulder_pan_joint", names
FJ = robot.find_joints("finger_joint")[0][0]

DH = torch.tensor([(0.089159, 0, math.pi / 2), (0, -0.425, 0), (0, -0.39225, 0), (0.10915, 0, math.pi / 2), (0.09465, 0, -math.pi / 2), (0.0823, 0, 0)], device=dev, dtype=torch.float64)
RZPI = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev, dtype=torch.float64))
def fk(q):
    Tm = RZPI.expand(q.shape[0], 4, 4).clone()
    for j in range(6):
        d, a_, al = DH[j]; c, s = torch.cos(q[:, j]), torch.sin(q[:, j]); ca, sa = torch.cos(al), torch.sin(al)
        A = torch.zeros(q.shape[0], 4, 4, device=dev, dtype=torch.float64)
        A[:, 0, 0] = c; A[:, 0, 1] = -s * ca; A[:, 0, 2] = s * sa; A[:, 0, 3] = a_ * c
        A[:, 1, 0] = s; A[:, 1, 1] = c * ca; A[:, 1, 2] = -c * sa; A[:, 1, 3] = a_ * s
        A[:, 2, 1] = sa; A[:, 2, 2] = ca; A[:, 2, 3] = d; A[:, 3, 3] = 1
        Tm = Tm @ A
    return Tm[:, :3, 3] + 0.13 * Tm[:, :3, 2], Tm[:, :3, :3]
def res9(q): p_, R = fk(q); return torch.cat([p_, R[:, :, 0], R[:, :, 2]], 1)
def ik(q, p_des, R_des, iters=30, lam=0.02):
    tgt = torch.cat([p_des, R_des[:, :, 0], R_des[:, :, 2]], 1); I9 = torch.eye(9, device=dev, dtype=torch.float64)
    for _ in range(iters):
        r = res9(q); err = tgt - r
        qq = q[:, None, :] + 1e-6 * torch.eye(6, device=dev, dtype=torch.float64)[None]
        J = ((res9(qq.reshape(-1, 6)).reshape(-1, 6, 9) - r[:, None, :]) / 1e-6).transpose(1, 2)
        q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + lam ** 2 * I9, err[..., None]))[..., 0]
    return q
def zax(q):
    w, x, y, z = q.unbind(-1); return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
def inhand_deg(): return float(torch.rad2deg(torch.acos((zax(obj.data.root_quat_w) * zax(eef.data.target_quat_w[:, 0, :])).sum(-1).abs().clamp(max=1)))[0])
def tilt_deg(): q = obj.data.root_quat_w; return float(torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))[0])

with torch.inference_mode():
    q0 = robot.data.joint_pos[:, :6].double().clone(); p0, R0 = fk(q0)
    Rd = R0.clone(); Rd[:, :, 2] = torch.tensor([0, 0, -1.0], device=dev, dtype=torch.float64)
    x_ = R0[:, :, 0] - (R0[:, :, 0] * Rd[:, :, 2]).sum(-1, keepdim=True) * Rd[:, :, 2]; Rd[:, :, 0] = x_ / x_.norm(dim=-1, keepdim=True); Rd[:, :, 1] = torch.cross(Rd[:, :, 2], Rd[:, :, 0], dim=-1)
    q = q0.clone(); tgt = torch.tensor([START_EE], device=dev, dtype=torch.float64)
    for k in range(1, 41): q = ik(q, p0 + (tgt - p0) * k / 40, Rd, iters=8)  # straight-line continuation (stays on the same IK branch)
    q = ik(q, tgt, Rd); pe, _ = fk(q); print("START q", q[0].tolist(), "EE", pe[0].tolist(), "err mm", float((pe - tgt).norm()) * 1000, flush=True)
    def hold(qa, grip, n, gear_pose=None):
        for _ in range(n):
            if gear_pose is not None:
                obj.write_root_pose_to_sim(gear_pose); obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
            act = torch.zeros(1, e.action_manager.total_action_dim, device=dev); act[:, :6] = ((qa - OFF) / SC).float(); act[:, 6] = grip
            e.step(act)
    jp = robot.data.joint_pos.clone(); jp[:, :6] = q.float(); robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    hold(q, -1.0, 15)
    ee = eef.data.target_pos_w[:, 0, :].clone()
    gp = torch.cat([ee - torch.tensor([[0, 0, 0.013]], device=dev), torch.tensor([[1.0, 0, 0, 0]], device=dev)], 1)
    hold(q, 1.0, 40, gp)   # close on the gear held in place
    hold(q, 1.0, 60)       # gear free: does the grasp hold?
    ee = eef.data.target_pos_w[0, 0]; eq = eef.data.target_quat_w[0, 0]; g = obj.data.root_pos_w[0]; gq = obj.data.root_quat_w[0]
    from isaaclab.utils.math import quat_inv, quat_apply, quat_mul
    g_in_ee = quat_apply(quat_inv(eq)[None], (g - ee)[None])[0]; gq_in_ee = quat_mul(quat_inv(eq)[None], gq[None])[0]
    held = bool((g - ee).norm() < 0.05)
    bn = robot.body_names; w3 = bn.index("wrist_3_link"); bp, bq = robot.data.body_pos_w[0], robot.data.body_quat_w[0]
    rel = {}
    for i, n in enumerate(bn):
        rel[n] = dict(pos=quat_apply(quat_inv(bq[w3])[None], (bp[i] - bp[w3])[None])[0].tolist(), quat=quat_mul(quat_inv(bq[w3])[None], bq[i][None])[0].tolist())
    # gear render mesh in the gear root frame
    st = omni.usd.get_context().get_stage(); root = st.GetPrimAtPath("/World/envs/env_0/Object"); xc = UsdGeom.XformCache(0); V, F, off = [], [], 0
    for pr in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not pr.IsA(UsdGeom.Mesh): continue
        m = UsdGeom.Mesh(pr); pts = m.GetPointsAttr().Get(); cnt = m.GetFaceVertexCountsAttr().Get(); idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts: continue
        M = np.array(xc.ComputeRelativeTransform(pr, root)[0]); P = np.array(pts, float) @ M[:3, :3] + M[3, :3]
        k = 0
        for c in cnt:
            for t in range(1, c - 1): F.append((off + idx[k], off + idx[k + t], off + idx[k + t + 1]))
            k += c
        V.append(P); off += len(P)
    V = np.concatenate(V)
    with open(os.path.join(OUT, f"gear_{GRIP_GEAR}.obj"), "w") as f:
        for v in V: f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in F: f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    res = dict(start_q=q[0].tolist(), start_ee=pe[0].tolist(), finger_joints={n: float(robot.data.joint_pos[0, i]) for i, n in enumerate(names) if i >= 6},
               gear_in_ee_pos=g_in_ee.tolist(), gear_in_ee_quat=gq_in_ee.tolist(), inhand_deg=inhand_deg(), gear_tilt_deg=tilt_deg(), held=held,
               gear_ee_dist_mm=float((g - ee).norm()) * 1000, body_rel_wrist3=rel, gear_mesh=dict(n_vert=int(len(V)), n_face=len(F), bbox_min=V.min(0).tolist(), bbox_max=V.max(0).tolist()))
    json.dump(res, open(os.path.join(OUT, f"grip_probe{SUF}.json"), "w"), indent=1)
    print("GRIP", json.dumps({k: v for k, v in res.items() if k != "body_rel_wrist3"}), flush=True)
sys.stdout.flush(); os._exit(0)
