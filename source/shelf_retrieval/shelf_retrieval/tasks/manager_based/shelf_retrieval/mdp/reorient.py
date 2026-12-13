"""Reorient-FromHandoff (11-30, experiments/2026-11-30_reorient.md): all-RL "turn the gear upright" stage between the carry
hand-off and the InsertFromBridge insertion policy (model_5700), replacing the scripted bridge.

Target range (RO_*): from the recorded bridge-end states the bridge reached (experiments/insert_bridge/record/train.pt,
held, tilt < 10 deg, xy < 4 mm, |z - 0.48| < 1 cm: 1,681 of 2,993; experiments/reorient/target). Used only as goal values,
never to move the robot:
- gear root within RO_XY of the axle (xy), root z in RO_Z, gear tilt <= RO_TILT_DEG;
- arm joints inside RO_Q_LO / RO_Q_HI (core p1 / p99 widened by RO_Q_MARGIN): the wrist pose InsertFromBridge starts from
  (its arm action is an absolute pose + 0.1 rad x action, so a far start pose would swing the arm on its first step);
- at rest: arm joint speed norm <= RO_QD_MAX and gear linear speed <= RO_V_MAX (core p99).
Success: all of the above for RO_HOLD_STEPS consecutive steps.

Per-step state (_ro_state, cached by env.common_step_counter): start references are taken at episode step RO_REF_STEP (after
the recorded state settles in the closed fingers); slip = gear centre in the EE frame moved > RO_SLIP_M or in-hand angle
changed > RO_SLIP_DEG from the reference; drop = gear centre > RO_DROP_M from the EE point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

from .rewards import _inhand_deg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

RO_PEG_XY = (0.0, 0.62)
RO_TARGET_Z = 0.479  # core median 0.4792
RO_XY = 0.004  # core: < 4 mm by definition (p99 3.9 mm)
RO_Z = (0.470, 0.490)  # core min / max 0.4726 / 0.4855
RO_TILT_DEG = 2.0  # core p99 0.69 deg (max 7.4); see the doc for the margin
RO_Q_LO = (1.125, -0.888, -1.478, -1.105, -2.703, 5.138)  # core p1 (pan, lift, elbow, wrist 1-3)
RO_Q_HI = (1.707, -0.003, 0.002, -0.185, -0.819, 5.747)  # core p99
RO_Q_MARGIN = 0.10
RO_QD_MAX = 0.5  # core p99 0.51 rad/s
RO_V_MAX = 0.13  # core p99 0.130 m/s
RO_HOLD_STEPS = 10
RO_REF_STEP = 3
RO_SLIP_M = 0.015
RO_SLIP_DEG = 15.0
RO_DROP_M = 0.08
RO_FJ_D = 0.03  # joint closeness scales (V2)
RO_FJ_TILT = 10.0


def _tilt_deg(q: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.acos((1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0)))


def ro_region(env) -> dict:
    """Success range: the RO_* defaults (V0-V2), or the env cfg's `ro_region` dict (V3: from the InsertFromBridge tolerance study)."""
    r = dict(xy=RO_XY, z=RO_Z, tilt=RO_TILT_DEG, q_margin=RO_Q_MARGIN, q_mask=(True,) * 6, qd_mask=(True,) * 6)
    # q_mask: joints the box applies to; qd_mask: joints in the at-rest test (joint speed norm <= RO_QD_MAX)
    r.update(getattr(getattr(env, "cfg", None), "ro_region", None) or {})
    return r


def _buf(env: ManagerBasedRLEnv) -> dict:
    b = getattr(env, "_ro", None)
    if b is None or b["streak"].shape[0] != env.num_envs:
        n, dev = env.num_envs, env.device
        rr = ro_region(env)
        z = lambda: torch.zeros(n, device=dev)
        f = lambda: torch.zeros(n, dtype=torch.bool, device=dev)
        b = {"step": -1, "streak": torch.zeros(n, dtype=torch.long, device=dev), "succ": f(), "slip": f(), "drop": f(),
             "in_region": f(), "off_ref": torch.zeros(n, 3, device=dev), "ih_ref": z(),
             "d": z(), "tilt": z(), "exc": z(), "d_prev": z(), "tilt_prev": z(), "exc_prev": z(),
             "fd": z(), "ft": z(), "fd_prev": z(), "ft_prev": z(), "fj": z(), "fj_prev": z(), "first": torch.ones(n, dtype=torch.bool, device=dev),
             # per-episode records (eval): first success step and state, min tilt / min distance, slip / drop amounts
             "t_succ": torch.full((n,), -1, dtype=torch.long, device=dev), "succ_state": torch.zeros(n, 6, device=dev),
             "min_tilt": torch.full((n,), 999.0, device=dev), "min_d": torch.full((n,), 9.0, device=dev),
             "slip_m": z(), "slip_deg": z(), "last": {},
             "q_lo": torch.where(torch.tensor(rr["q_mask"], device=dev), torch.tensor(RO_Q_LO, device=dev) - rr["q_margin"], torch.tensor(-1e9, device=dev)),
             "q_hi": torch.where(torch.tensor(rr["q_mask"], device=dev), torch.tensor(RO_Q_HI, device=dev) + rr["q_margin"], torch.tensor(1e9, device=dev)),
             "region": rr,
             "target": torch.tensor([*RO_PEG_XY, RO_TARGET_Z], device=dev)}
        env._ro = b
    return b


def _ro_state(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
              ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
              arm_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                                                            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"])) -> dict:
    b = _buf(env)
    if b["step"] == env.common_step_counter:
        return b
    obj = env.scene[object_cfg.name]
    robot = env.scene[arm_cfg.name]
    if arm_cfg.joint_ids is None or isinstance(arm_cfg.joint_ids, slice):
        arm_cfg.resolve(env.scene)
    g = obj.data.root_pos_w - env.scene.env_origins
    eef = env.scene[ee_frame_cfg.name].data
    ee = eef.target_pos_w[:, 0, :] - env.scene.env_origins
    off = quat_apply_inverse(eef.target_quat_w[:, 0, :], g - ee)  # gear centre in the EE frame
    ih = _inhand_deg(env, object_cfg, ee_frame_cfg)
    tilt = _tilt_deg(obj.data.root_quat_w)
    q = robot.data.joint_pos[:, arm_cfg.joint_ids]
    qd = robot.data.joint_vel[:, arm_cfg.joint_ids]
    exc = (torch.relu(b["q_lo"] - q) + torch.relu(q - b["q_hi"])).sum(dim=1)
    xy = (g[:, :2] - b["target"][:2]).norm(dim=1)
    d = (g - b["target"]).norm(dim=1)
    early = env.episode_length_buf <= RO_REF_STEP
    b["off_ref"] = torch.where(early[:, None], off, b["off_ref"])
    b["ih_ref"] = torch.where(early, ih, b["ih_ref"])
    slip_m = (off - b["off_ref"]).norm(dim=1)
    slip_deg = (ih - b["ih_ref"]).abs()
    dist_ee = (g - ee).norm(dim=1)
    b["drop"] = ~early & (dist_ee > RO_DROP_M)
    b["slip"] = ~early & ~b["drop"] & ((slip_m > RO_SLIP_M) | (slip_deg > RO_SLIP_DEG))
    b["slip_m"] = torch.where(early, torch.zeros_like(slip_m), torch.maximum(b["slip_m"], slip_m))
    b["slip_deg"] = torch.where(early, torch.zeros_like(slip_deg), torch.maximum(b["slip_deg"], slip_deg))
    rr = b["region"]
    region = ((xy <= rr["xy"]) & (g[:, 2] >= rr["z"][0]) & (g[:, 2] <= rr["z"][1]) & (tilt <= rr["tilt"]) & (exc <= 0.0)
              & ((qd * torch.tensor(rr["qd_mask"], device=qd.device, dtype=qd.dtype)).norm(dim=1) <= RO_QD_MAX) & (obj.data.root_lin_vel_w.norm(dim=1) <= RO_V_MAX))
    b["in_region"] = region
    b["streak"] = torch.where(region & ~early, b["streak"] + 1, torch.zeros_like(b["streak"]))
    b["succ"] = b["streak"] >= RO_HOLD_STEPS
    new = b["succ"] & (b["t_succ"] < 0)
    b["t_succ"] = torch.where(new, env.episode_length_buf, b["t_succ"])
    b["succ_state"] = torch.where(new[:, None], torch.stack([g[:, 2], xy * 1e3, tilt, ih, qd.norm(dim=1), exc], 1), b["succ_state"])
    b["min_tilt"] = torch.where(early, tilt, torch.minimum(b["min_tilt"], tilt))
    b["min_d"] = torch.where(early, d, torch.minimum(b["min_d"], d))
    # progress terms: previous values (first step of an episode: delta 0)
    for k, v in (("d", d), ("tilt", tilt), ("exc", exc), ("fd", torch.exp(-xy / 0.005) + torch.exp(-(g[:, 2] - RO_TARGET_Z).abs() / 0.005)),
                 ("ft", torch.exp(-tilt / 3.0)),
                 # joint closeness (V2): high only when the gear is near the target point AND upright, so neither can be traded
                 # for the other (V1 lowered the gear ~9 cm to turn it more easily)
                 ("fj", torch.exp(-d / RO_FJ_D) * torch.exp(-tilt / RO_FJ_TILT))):
        b[k + "_prev"] = torch.where(b["first"], v, b[k])
        b[k] = v
    b["first"][:] = False
    b["step"] = env.common_step_counter
    return b


def ro_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _ro_state(env)["succ"]


def ro_slipped(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _ro_state(env)["slip"]


def ro_dropped(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _ro_state(env)["drop"]


def ro_event(env: ManagerBasedRLEnv, key: str) -> torch.Tensor:
    """1 / step_dt on the step `key` (succ / slip / drop) fires: weight = the per-event amount."""
    return _ro_state(env)[key].float() / env.step_dt


def ro_progress(env: ManagerBasedRLEnv, key: str, max_step: float = 1e9) -> torch.Tensor:
    """(prev - now) / step_dt for key d (m to the target point), tilt (deg), exc (rad outside the joint box); for fd / ft
    (closeness, 0..2 / 0..1) (now - prev) / step_dt. Per-step change clipped to +-max_step. Weight = reward per unit."""
    b = _ro_state(env)
    dv = b[key + "_prev"] - b[key]
    if key in ("fd", "ft", "fj"):
        dv = -dv
    return dv.clamp(-max_step, max_step) / env.step_dt


def ro_reset(env: ManagerBasedRLEnv, env_ids: torch.Tensor):
    """Reset event (after the hand-off state reset): snapshot of the finished episodes for eval scripts, then clear."""
    b = _buf(env)
    for k in ("succ", "slip", "drop", "t_succ", "succ_state", "min_tilt", "min_d", "slip_m", "slip_deg"):
        if k not in b["last"]:
            b["last"][k] = b[k].clone()
        b["last"][k][env_ids] = b[k][env_ids]
    b["streak"][env_ids] = 0
    for k in ("succ", "slip", "drop", "in_region"):
        b[k][env_ids] = False
    b["t_succ"][env_ids] = -1
    b["succ_state"][env_ids] = 0.0
    b["min_tilt"][env_ids] = 999.0
    b["min_d"][env_ids] = 9.0
    b["slip_m"][env_ids] = 0.0
    b["slip_deg"][env_ids] = 0.0
    b["first"][env_ids] = True


# ---- V4 (12-01): gears held at >= 30 deg in the hand get stood up by V3 but handed over far from the axle (xy p50 ~50 mm, z ~0.35).
RO_HARD_INHAND = 30.0


def _hard_mask(env, min_inhand: float) -> torch.Tensor:
    ih = getattr(env, "_episode_start_inhand", None)
    return (ih >= min_inhand).float() if ih is not None else torch.zeros(env.num_envs, device=env.device)


def ro_progress_hard(env: ManagerBasedRLEnv, key: str, max_step: float = 1e9, min_inhand: float = RO_HARD_INHAND) -> torch.Tensor:
    """ro_progress, only for episodes whose hand-off in-hand angle (env._episode_start_inhand) is >= min_inhand."""
    return ro_progress(env, key, max_step) * _hard_mask(env, min_inhand)


def ro_place_hard(env: ManagerBasedRLEnv, min_inhand: float = RO_HARD_INHAND, xy_scale: float = 0.02, z_scale: float = 0.04,
                  max_tilt: float = 12.0, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """Per-step placement term for hard episodes (in-hand >= min_inhand): exp(-xy / xy_scale) * exp(-|z - RO_TARGET_Z| / z_scale) while the
    gear is upright (tilt <= max_tilt) and held (within RO_DROP_M of the EE point); 0 otherwise. 1 at the target point."""
    obj = env.scene[object_cfg.name]
    g = obj.data.root_pos_w - env.scene.env_origins
    xy = torch.norm(g[:, :2] - torch.tensor(RO_PEG_XY, device=env.device), dim=1)
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0, :] - env.scene.env_origins
    held = torch.norm(g - ee, dim=1) < RO_DROP_M
    v = torch.exp(-xy / xy_scale) * torch.exp(-(g[:, 2] - RO_TARGET_Z).abs() / z_scale) * (_tilt_deg(obj.data.root_quat_w) <= max_tilt).float() * held.float()
    return v * _hard_mask(env, min_inhand)
