"""Grasp-FromPregrasp (11-30, experiments/2026-11-30_grasp_pregrasp.md): short grasp task for the cuRobo hybrid.

Episode starts with the gripper open, pointing straight down, 10 cm above the gear root (the pre-grasp pose cuRobo plans to),
with a small arrival error. Success = gear held and lifted >= GP_LIFT above its start height for GP_HOLD_STEPS consecutive
steps. Ends early (small penalty) if the gear slides more than GP_PUSH_XY horizontally before success, or tips >= GP_TIP_DEG
while still near the floor.

One per-step state update (_gp_state, cached by env.common_step_counter) serves the terminations and the rewards; the
termination manager runs before the reward manager in ManagerBasedRLEnv.step, so both see the same step."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .rewards import _gear_grasp_now, _inhand_deg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GP_LIFT = 0.05  # success lift above the start root height (m)
GP_HOLD_STEPS = 10  # consecutive lifted + held steps for success
GP_HELD_DIST = 0.05  # gear root within this of the EE point counts as physically in the hand (grasp mask allows 10 cm)
GP_PUSH_XY = 0.02  # horizontal gear displacement before success that ends the episode (m)
GP_TIP_DEG = 20.0  # gear tilt that ends the episode while the gear is near the floor
GP_TIP_ZMAX = 0.02  # "near the floor": root less than this above its start height (a gear standing on its rim is ~3 cm up)

# UR5 DH (same as experiments/shelf_diag/vgrasp.py, scripts/curobo/grip_probe.py), EE point 0.13 m along the tool z axis
_DH = [(0.089159, 0, math.pi / 2), (0, -0.425, 0), (0, -0.39225, 0), (0.10915, 0, math.pi / 2), (0.09465, 0, -math.pi / 2), (0.0823, 0, 0)]


def _fk(q: torch.Tensor):
    dh = torch.tensor(_DH, device=q.device, dtype=q.dtype)
    T = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], device=q.device, dtype=q.dtype)).expand(q.shape[0], 4, 4).clone()
    for j in range(6):
        d, a, al = dh[j]
        c, s = torch.cos(q[:, j]), torch.sin(q[:, j])
        ca, sa = torch.cos(al), torch.sin(al)
        A = torch.zeros(q.shape[0], 4, 4, device=q.device, dtype=q.dtype)
        A[:, 0, 0] = c; A[:, 0, 1] = -s * ca; A[:, 0, 2] = s * sa; A[:, 0, 3] = a * c
        A[:, 1, 0] = s; A[:, 1, 1] = c * ca; A[:, 1, 2] = -c * sa; A[:, 1, 3] = a * s
        A[:, 2, 1] = sa; A[:, 2, 2] = ca; A[:, 2, 3] = d; A[:, 3, 3] = 1
        T = T @ A
    return T[:, :3, 3] + 0.13 * T[:, :3, 2], T[:, :3, :3]


def _res9(q):
    p, R = _fk(q)
    return torch.cat([p, R[:, :, 0], R[:, :, 2]], 1)


def ik_down(q0: torch.Tensor, p_des: torch.Tensor, yaw: torch.Tensor, iters: int = 40, lam: float = 0.02):
    """Batched DLS IK (float64): EE point at p_des (robot base frame), tool z straight down, tool x at angle `yaw` from the
    reset-pose tool x (world -x for the pre-grasp reset pose; yaw 0 = the reset yaw). Returns joints and position error."""
    q = q0.clone()
    _, R0 = _fk(q0)
    x0 = R0[:, :, 0].clone(); x0[:, 2] = 0; x0 = x0 / x0.norm(dim=1, keepdim=True)
    c, s = torch.cos(yaw), torch.sin(yaw)
    xd = torch.stack([c * x0[:, 0] - s * x0[:, 1], s * x0[:, 0] + c * x0[:, 1], torch.zeros_like(c)], 1)
    zd = torch.zeros_like(xd); zd[:, 2] = -1.0
    tgt = torch.cat([p_des, xd, zd], 1)
    I9 = torch.eye(9, device=q.device, dtype=q.dtype)
    E6 = 1e-6 * torch.eye(6, device=q.device, dtype=q.dtype)[None]
    for _ in range(iters):
        r = _res9(q)
        err = tgt - r
        J = ((_res9((q[:, None, :] + E6).reshape(-1, 6)).reshape(-1, 6, 9) - r[:, None, :]) / 1e-6).transpose(1, 2)
        q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + lam ** 2 * I9, err[..., None]))[..., 0]
    p, _ = _fk(q)
    return q, (p - p_des).norm(dim=1)


def _buf(env: ManagerBasedRLEnv) -> dict:
    b = getattr(env, "_gp", None)
    if b is None or b["g0"].shape[0] != env.num_envs:
        n, dev = env.num_envs, env.device
        b = {"g0": torch.zeros(n, 3, device=dev), "streak": torch.zeros(n, dtype=torch.long, device=dev),
             "succ": torch.zeros(n, dtype=torch.bool, device=dev), "push": torch.zeros(n, dtype=torch.bool, device=dev),
             "tip": torch.zeros(n, dtype=torch.bool, device=dev), "inhand": torch.zeros(n, device=dev),
             "maxdisp": torch.zeros(n, device=dev), "lifted_ever": torch.zeros(n, dtype=torch.bool, device=dev),
             "step": -1, "ik_err": torch.zeros(n, device=dev), "succ_ever": torch.zeros(n, dtype=torch.bool, device=dev),
             "t_succ": torch.full((n,), -1, dtype=torch.long, device=dev), "raised_ever": torch.zeros(n, dtype=torch.bool, device=dev),
             "drop": torch.zeros(n, dtype=torch.bool, device=dev), "maxtilt_floor": torch.zeros(n, device=dev)}
        b["last"] = {}
        env._gp = b
    return b


def reset_arm_pregrasp(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    height: float = 0.10,
    xy_noise: float = 0.005,
    z_noise: float = 0.005,
    yaw_range: float = math.radians(30.0),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Arm to the pre-grasp pose over the gear: EE point `height` above the gear root (+- xy_noise, +- z_noise, uniform),
    gripper straight down, yaw uniform in +- yaw_range around the reset yaw; gripper open, velocities 0. Run after the
    scene / gear resets (uses the gear pose they wrote). Also resets the per-episode success / push / tip state."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    n = len(env_ids)
    dev = env.device
    g = obj.data.root_pos_w[env_ids] - env.scene.env_origins[env_ids]
    u = lambda lo, hi, k=1: lo + (hi - lo) * torch.rand(n, k, device=dev, dtype=torch.float64)
    p_des = g.double() + torch.tensor([0.0, 0.0, height], device=dev, dtype=torch.float64)
    p_des[:, :2] += u(-xy_noise, xy_noise, 2)
    p_des[:, 2:] += u(-z_noise, z_noise)
    yaw = u(-yaw_range, yaw_range)[:, 0]
    jp = robot.data.default_joint_pos[env_ids].clone()
    q, err = ik_down(jp[:, :6].double(), p_des, yaw)
    jp[:, :6] = q.float()
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=env_ids)
    robot.set_joint_position_target(jp, env_ids=env_ids)
    b = _buf(env)
    # snapshot of the finished episode (read by eval scripts after env.step, which resets done envs in the same call)
    for k in ("succ_ever", "t_succ", "inhand", "maxdisp", "raised_ever", "drop", "lifted_ever", "ik_err", "maxtilt_floor"):
        if k not in b["last"]:
            b["last"][k] = b[k].clone()
        b["last"][k][env_ids] = b[k][env_ids]
    b["g0"][env_ids] = g
    b["streak"][env_ids] = 0
    b["t_succ"][env_ids] = -1
    for k in ("succ", "push", "tip", "lifted_ever", "succ_ever", "raised_ever", "drop"):
        b[k][env_ids] = False
    for k in ("inhand", "maxdisp", "maxtilt_floor"):
        b[k][env_ids] = 0.0
    b["ik_err"][env_ids] = err.float()


def _gp_state(env: ManagerBasedRLEnv, finger_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["finger_joint"]),
              object_cfg: SceneEntityCfg = SceneEntityCfg("object"), ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> dict:
    b = _buf(env)
    if b["step"] == env.common_step_counter:
        return b
    obj = env.scene[object_cfg.name]
    g = obj.data.root_pos_w - env.scene.env_origins
    ee = env.scene[ee_frame_cfg.name].data.target_pos_w[:, 0, :] - env.scene.env_origins
    q = obj.data.root_quat_w
    tilt = torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
    # start height = the settled root height: the gear spawns 5 mm up and drops onto the floor in the first steps
    b["g0"][:, 2] = torch.where(env.episode_length_buf <= 5, g[:, 2], b["g0"][:, 2])
    rise = g[:, 2] - b["g0"][:, 2]
    disp = (g[:, :2] - b["g0"][:, :2]).norm(dim=1)
    held = _gear_grasp_now(env, finger_cfg, object_cfg, ee_frame_cfg) & ((g - ee).norm(dim=1) < GP_HELD_DIST)
    lifted = held & (rise >= GP_LIFT)
    b["lifted_ever"] |= lifted
    b["streak"] = torch.where(lifted, b["streak"] + 1, torch.zeros_like(b["streak"]))
    succ = b["streak"] >= GP_HOLD_STEPS
    first = succ & ~b["succ_ever"]
    # before the first success: largest horizontal gear displacement (pre-lift push) and floor tilt
    pre = ~b["succ_ever"]
    b["maxdisp"] = torch.where(pre, torch.maximum(b["maxdisp"], disp), b["maxdisp"])
    b["maxtilt_floor"] = torch.where(pre & (rise < GP_TIP_ZMAX), torch.maximum(b["maxtilt_floor"], tilt), b["maxtilt_floor"])
    b["inhand"] = torch.where(first, _inhand_deg(env, object_cfg, ee_frame_cfg), b["inhand"])
    b["t_succ"] = torch.where(first, env.episode_length_buf, b["t_succ"])
    b["succ_ever"] |= succ
    b["succ"] = first
    # drop: the gear was held >= 2 cm up, then is out of the hand and back within 1 cm of its start height
    b["raised_ever"] |= held & (rise >= 0.02)
    b["drop"] |= b["raised_ever"] & ~held & (rise < 0.01)
    b["push"] = pre & ~first & (disp > GP_PUSH_XY)
    b["tip"] = pre & ~first & ~b["push"] & (tilt >= GP_TIP_DEG) & (rise < GP_TIP_ZMAX)
    b["step"] = env.common_step_counter
    return b


# ---- terminations
def gp_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _gp_state(env)["succ"]


def gp_pushed(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _gp_state(env)["push"]


def gp_tipped(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _gp_state(env)["tip"]


# ---- rewards (one-shot terms are divided by step_dt, so the weight is the per-event value)
def gp_success_bonus(env: ManagerBasedRLEnv, base: float = 0.3, tilt_scale_deg: float = 10.0) -> torch.Tensor:
    """On the success step: base + (1 - base) * exp(-in-hand angle / tilt_scale_deg) (1 deg 0.93, 5 deg 0.72, 15 deg 0.46,
    30 deg 0.33), / step_dt; else 0."""
    b = _gp_state(env)
    v = base + (1 - base) * torch.exp(-b["inhand"] / tilt_scale_deg)
    return torch.where(b["succ"], v, torch.zeros_like(v)) / env.step_dt  # "succ" is true on the first success step only


def gp_fail_event(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 / step_dt on the step a push or tip termination fires (use a negative weight)."""
    b = _gp_state(env)
    return (b["push"] | b["tip"]).float() / env.step_dt
