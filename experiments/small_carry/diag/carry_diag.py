"""Carry diagnosis (11-26, test only): Place-V0 + carry policy model_4123, gear swapped by GEAR=medium|large (centred USD +
mass), deterministic, one full episode. Saves per step / env (float16 where possible) to --out (.npz):
gear pos (env frame) / quat, EE point pos / quat (ee_frame, 13 cm past wrist_3), finger joint, arm joint vel, gear lin vel,
env grasp mask, done, and the finger point closest to the gear (gear frame: radius from the gear axis, height above the
gear root) with the finger body it belongs to. Finger points = the finger / knuckle / pad meshes of the robot USD (as
scripted_insert_3axle.py)."""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser(); p.add_argument("--num_envs", type=int, default=256); p.add_argument("--seed", type=int, default=42)
p.add_argument("--steps", type=int, default=600); p.add_argument("--out", required=True); p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-V0")
p.add_argument("--carry", default=os.path.expanduser("~/locked_checkpoints/place_carry_holdorig_model_4123/model_4123.pt"))
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True; sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch, numpy as np  # noqa
from rsl_rl.runners import OnPolicyRunner  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed; cfg.rewards.action_rate.weight = -0.005
_A = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
GEAR = os.environ.get("GEAR", "medium")
if GEAR != "keep":
    _G = {"medium": ("factory_gear_medium_centered.usd", 0.012), "large": ("factory_gear_large_centered.usd", 0.026), "small": ("factory_gear_small_centered.usd", 0.0049)}[GEAR]
    if GEAR == "small": cfg.sim.physx.gpu_collision_stack_size = 2 ** 29
    cfg.scene.object.spawn.usd_path = _A + _G[0]; cfg.scene.object.spawn.mass_props.mass = _G[1]
print("DIAG task", a.task, "gear", os.path.basename(cfg.scene.object.spawn.usd_path), cfg.scene.object.spawn.mass_props.mass, "ckpt", a.carry, flush=True)
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a); agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.carry)
pol = runner.get_inference_policy(device="cuda:0")
N = e.num_envs; dev = e.device; O = e.scene.env_origins; robot = e.scene["robot"]; obj = e.scene["object"]; eef = e.scene["ee_frame"]
FJ = robot.find_joints("finger_joint")[0][0]
arm = robot.find_joints(["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"], preserve_order=True)[0]
from pxr import Usd, UsdGeom
import omni.usd
stage = omni.usd.get_context().get_stage(); xc = UsdGeom.XformCache(0); FB, FP, FN = [], [], []
for bi, bn in enumerate(robot.body_names):
    if not any(k_ in bn for k_ in ("finger", "knuckle", "pad")): continue
    bpr = [p_ for p_ in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()) if p_.GetName() == bn]
    if not bpr: continue
    acc = []
    for p_ in Usd.PrimRange(bpr[0], Usd.TraverseInstanceProxies()):
        if p_.IsA(UsdGeom.Mesh):
            M = np.array(xc.ComputeRelativeTransform(p_, bpr[0])[0]); PP = np.array(UsdGeom.Mesh(p_).GetPointsAttr().Get(), float); acc.append(PP @ M[:3, :3] + M[3, :3])
    if acc:
        FB.append(bi); FN.append(bn); FP.append(torch.tensor(np.concatenate(acc)[::2], device=dev, dtype=torch.float32))
print("finger bodies", FN, [len(x) for x in FP], flush=True)


def qmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).view(*q.shape[:-1], 3, 3)


def closest_finger():
    """closest finger point to the gear: (distance from the gear axis r, height above the gear root h, body index, 3D gap
    to the gear's outer cylinder (r - R_out) proxy returned as r and h only)."""
    Rg = qmat(obj.data.root_quat_w); cg = obj.data.root_pos_w
    best_d = torch.full((N,), 9.0, device=dev); best_r = best_d.clone(); best_h = best_d.clone(); best_b = torch.zeros(N, dtype=torch.long, device=dev)
    for k, (b, P_) in enumerate(zip(FB, FP)):
        R_ = qmat(robot.data.body_quat_w[:, b]); pw = torch.einsum("nij,pj->npi", R_, P_) + robot.data.body_pos_w[:, b][:, None, :]
        pl = torch.einsum("nji,npj->npi", Rg, pw - cg[:, None, :])  # gear frame
        r = torch.norm(pl[..., :2], dim=-1); h = pl[..., 2]
        # distance to the gear volume approximated as a cylinder r <= RG, h in [H0, H1]
        dr = (r - RG).clamp(min=0); dh = torch.maximum(H0 - h, h - H1).clamp(min=0); d = torch.sqrt(dr ** 2 + dh ** 2)
        dm, idx = d.min(1); rr = r.gather(1, idx[:, None])[:, 0]; hh = h.gather(1, idx[:, None])[:, 0]
        upd = dm < best_d
        best_d = torch.where(upd, dm, best_d); best_r = torch.where(upd, rr, best_r); best_h = torch.where(upd, hh, best_h); best_b = torch.where(upd, k, best_b)
    return best_d, best_r, best_h, best_b


_op = stage.GetPrimAtPath("/World/envs/env_0/Object")
_bb = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeRelativeBound(_op, _op).ComputeAlignedRange()
_mn, _mx = np.array(_bb.GetMin()), np.array(_bb.GetMax())
RG = float(max(abs(_mn[:2]).max(), abs(_mx[:2]).max())); H0, H1 = float(_mn[2]), float(_mx[2])
print("GEAR bbox (root frame) min", _mn.round(4), "max", _mx.round(4), "-> RG", round(RG, 4), "H", round(H0, 4), round(H1, 4), flush=True)  # gear tooth radius; gear spans 5-30 mm above the root
keys = ["g", "gq", "ee", "eeq", "fin", "qd", "gv", "held", "done", "cd", "cr", "ch", "cb"]
L = {k: [] for k in keys}
obs = env.get_observations()
with torch.inference_mode():
    for t in range(a.steps):
        obs, _, dones, _ = env.step(pol(obs))
        held = getattr(e, "_grasp_streaks", {}).get("grasp", {"mask": torch.zeros(N, dtype=torch.bool, device=dev)})["mask"]
        cd, cr, ch, cb = closest_finger()
        vals = dict(g=obj.data.root_pos_w - O, gq=obj.data.root_quat_w, ee=eef.data.target_pos_w[:, 0, :] - O, eeq=eef.data.target_quat_w[:, 0, :],
                    fin=robot.data.joint_pos[:, FJ], qd=robot.data.joint_vel[:, arm], gv=obj.data.root_lin_vel_w, held=held, done=dones.bool(),
                    cd=cd, cr=cr, ch=ch, cb=cb)
        for k in keys:
            L[k].append(vals[k].detach().cpu().numpy())
        if t % 100 == 0: print("t", t, flush=True)
np.savez_compressed(a.out, **{k: np.stack(v) for k, v in L.items()}, finger_names=np.array(FN), RG=RG)
print("SAVED", a.out, flush=True)
sys.stdout.flush(); os._exit(0)
