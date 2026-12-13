"""CarryFix4 (11-30, experiments/2026-11-30_carryfix4_large.md): CarryFix3 + a pre-lift push limit with a curriculum + an in-hand
angle bonus at the lift.

Per-step state (_cf4_state, cached by env.common_step_counter; the termination manager runs before the reward manager):
- start height: the settled gear root height (first 5 steps);
- "held": grasp mask of this step (finger closed on the gear, rewards._gear_grasp_now) AND gear root within 5 cm of the EE point;
- lift moment: first step held with the root >= CF4_LIFT_RISE above its start height;
- pre-lift push: largest horizontal gear displacement from its spawn point before the lift moment; the episode ends (small
  penalty) when it exceeds the current curriculum limit;
- hand-off: the persistent grasp mask (v2.1, as the pipeline's hand-off) with the gear within 3 cm (xy) of the peg;
- drop: after the lift and before the hand-off, the gear out of the grasp mask and within 1 cm of (or below) its start height for
  10 consecutive steps (+ the env's object_dropping termination, counted separately).

Curriculum (cf4_push_curriculum, a curriculum term: runs in _reset_idx before the events, so it sees the finished episodes):
limits CF4_LEVELS (10 -> 7 -> 5 -> 4 -> 3 cm). Over finished episodes at the current level, advance when at least
CF4_MIN_EPISODES episodes and CF4_MIN_STEPS env steps (x 24 per iteration) have passed at the level, the hand-off rate over the
last CF4_WINDOW episodes is >= CF4_ADV_HANDOFF, and the push-termination rate over them is <= CF4_ADV_PUSH. If the run collapses at
the first level (hand-off < CF4_LOOSEN_HANDOFF after CF4_LOOSEN_STEPS steps there), the first level is loosened once to CF4_LOOSE."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .rewards import _gear_grasp_now, _gear_grasped, _inhand_deg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CF4_LEVELS = [0.10, 0.07, 0.05, 0.04, 0.03]
CF4_LOOSE = 0.20  # model_8800 pushes p10 / p50 133 / 195 mm before the lift (1.6 % under 10 cm), so 15 cm would barely help
CF4_LIFT_RISE = 0.02
CF4_HELD_DIST = 0.05
CF4_HANDOFF_XY = 0.03
CF4_WINDOW = 1024  # finished episodes (4 x 256 envs)
CF4_MIN_EPISODES = 1024
CF4_MIN_STEPS = 100 * 24  # per env: 100 iterations at a level at least
CF4_ADV_HANDOFF = 0.60
CF4_ADV_PUSH = 0.15
CF4_LOOSEN_HANDOFF = 0.25
CF4_LOOSEN_STEPS = 200 * 24


def _buf(env: ManagerBasedRLEnv) -> dict:
    b = getattr(env, "_cf4", None)
    if b is None or b["g0"].shape[0] != env.num_envs:
        n, dev = env.num_envs, env.device
        z = lambda: torch.zeros(n, device=dev)
        f = lambda: torch.zeros(n, dtype=torch.bool, device=dev)
        b = {"g0": torch.zeros(n, 3, device=dev), "nstep": torch.zeros(n, dtype=torch.long, device=dev), "lifted": f(), "lift_now": f(),
             "t_lift": torch.full((n,), -1, dtype=torch.long, device=dev), "inhand_lift": z(), "maxdisp": z(), "push": f(),
             "handoff": f(), "inhand_handoff": z(), "t_handoff": torch.full((n,), -1, dtype=torch.long, device=dev), "lost": torch.zeros(n, dtype=torch.long, device=dev),
             "drop": f(), "step": -1, "last": {},
             # curriculum
             "level": 0, "levels": list(CF4_LEVELS), "lvl_steps0": 0, "lvl_eps": 0, "hist_h": [], "hist_p": [], "loosened": False,
             "level_log": []}
        env._cf4 = b
    return b


def cf4_limit(env: ManagerBasedRLEnv) -> float:
    b = _buf(env)
    return b["levels"][b["level"]]


def _cf4_state(env: ManagerBasedRLEnv, finger_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["finger_joint"]),
               object_cfg: SceneEntityCfg = SceneEntityCfg("object"), ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
               peg_xy: tuple[float, float] = (0.0, 0.62)) -> dict:
    b = _buf(env)
    if b["step"] == env.common_step_counter:
        return b
    obj = env.scene[object_cfg.name]
    g = obj.data.root_pos_w - env.scene.env_origins
    ee = env.scene[ee_frame_cfg.name].data.target_pos_w[:, 0, :] - env.scene.env_origins
    b["nstep"] += 1
    early = env.episode_length_buf <= 5
    b["g0"] = torch.where(early[:, None], g, b["g0"])  # spawn point, settled (the gear drops 5 mm in the first steps)
    rise = g[:, 2] - b["g0"][:, 2]
    disp = (g[:, :2] - b["g0"][:, :2]).norm(dim=1)
    held = _gear_grasp_now(env, finger_cfg, object_cfg, ee_frame_cfg) & ((g - ee).norm(dim=1) < CF4_HELD_DIST)
    pre = ~b["lifted"]
    b["maxdisp"] = torch.where(pre, torch.maximum(b["maxdisp"], disp), b["maxdisp"])
    lift_now = pre & held & (rise >= CF4_LIFT_RISE) & ~early
    b["inhand_lift"] = torch.where(lift_now, _inhand_deg(env, object_cfg, ee_frame_cfg), b["inhand_lift"])
    b["t_lift"] = torch.where(lift_now, env.episode_length_buf, b["t_lift"])
    b["lifted"] |= lift_now
    b["lift_now"] = lift_now
    b["push"] = pre & ~lift_now & (disp > cf4_limit(env))
    mask = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    xy = (g[:, :2] - torch.tensor(peg_xy, device=env.device)).norm(dim=1)
    hnew = ~b["handoff"] & mask & (xy < CF4_HANDOFF_XY)
    b["inhand_handoff"] = torch.where(hnew, _inhand_deg(env, object_cfg, ee_frame_cfg), b["inhand_handoff"])
    b["t_handoff"] = torch.where(hnew, env.episode_length_buf, b["t_handoff"])
    b["handoff"] |= hnew
    # lost = out of the grasp mask and back on a floor (or below its start height); "held" (5 cm) is too strict here: a rim grasp
    # carries the gear root > 5 cm from the EE point
    b["lost"] = torch.where(b["lifted"] & ~b["handoff"] & ~mask & (rise < 0.01), b["lost"] + 1, torch.zeros_like(b["lost"]))
    b["drop"] |= b["lost"] >= 10
    b["step"] = env.common_step_counter
    return b


def cf4_pushed(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _cf4_state(env)["push"]


def cf4_push_event(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 / step_dt on the push-termination step (negative weight = per-event penalty)."""
    return _cf4_state(env)["push"].float() / env.step_dt


def cf4_lift_bonus(env: ManagerBasedRLEnv, tilt_scale_deg: float = 15.0) -> torch.Tensor:
    """On the lift step: exp(-in-hand angle / tilt_scale_deg) (0 deg 1, 5 deg 0.72, 15 deg 0.37, 30 deg 0.14, 60 deg 0.02), / step_dt."""
    b = _cf4_state(env)
    v = torch.exp(-b["inhand_lift"] / tilt_scale_deg)
    return torch.where(b["lift_now"], v, torch.zeros_like(v)) / env.step_dt


def cf4_reset(env: ManagerBasedRLEnv, env_ids: torch.Tensor):
    """Reset event (after the scene / gear resets): snapshot of the finished episodes for eval scripts, then clear the state."""
    b = _buf(env)
    keys = ("lifted", "t_lift", "inhand_lift", "maxdisp", "push", "handoff", "inhand_handoff", "t_handoff", "drop", "nstep")
    for k in keys:
        if k not in b["last"]:
            b["last"][k] = b[k].clone()
        b["last"][k][env_ids] = b[k][env_ids]
    for k in ("lifted", "lift_now", "push", "handoff", "drop"):
        b[k][env_ids] = False
    for k in ("inhand_lift", "maxdisp", "inhand_handoff"):
        b[k][env_ids] = 0.0
    for k in ("t_lift", "t_handoff"):
        b[k][env_ids] = -1
    b["lost"][env_ids] = 0
    b["nstep"][env_ids] = 0
    b["g0"][env_ids] = (env.scene["object"].data.root_pos_w - env.scene.env_origins)[env_ids]


def cf4_push_curriculum(env: ManagerBasedRLEnv, env_ids, fixed_level: int = -1):
    """Curriculum term: updates the push limit from the finished episodes and returns the current limit in cm (logged by the
    curriculum manager as Curriculum/<term>). fixed_level >= 0 pins the level (evaluation)."""
    b = _buf(env)
    if fixed_level >= 0:
        b["level"] = fixed_level
        return b["levels"][b["level"]] * 100
    ids = torch.as_tensor(env_ids, device=env.device)
    fin = ids[b["nstep"][ids] > 0]  # skip the initial reset
    if len(fin):
        b["hist_h"] += b["handoff"][fin].tolist(); b["hist_p"] += b["push"][fin].tolist()
        b["hist_h"] = b["hist_h"][-CF4_WINDOW:]; b["hist_p"] = b["hist_p"][-CF4_WINDOW:]
        b["lvl_eps"] += len(fin)
    steps = env.common_step_counter - b["lvl_steps0"]
    if len(b["hist_h"]) >= CF4_WINDOW:
        h = sum(b["hist_h"]) / len(b["hist_h"]); p = sum(b["hist_p"]) / len(b["hist_p"])
        if b["lvl_eps"] >= CF4_MIN_EPISODES and steps >= CF4_MIN_STEPS and h >= CF4_ADV_HANDOFF and p <= CF4_ADV_PUSH \
                and b["level"] < len(b["levels"]) - 1:
            b["level"] += 1
            b["level_log"].append((env.common_step_counter, b["levels"][b["level"]], round(h, 3), round(p, 3)))
            b["lvl_steps0"] = env.common_step_counter; b["lvl_eps"] = 0; b["hist_h"] = []; b["hist_p"] = []
            print(f"[CF4 curriculum] step {env.common_step_counter}: push limit -> {b['levels'][b['level']] * 100:.0f} cm "
                  f"(hand-off {h:.3f}, push-term {p:.3f})", flush=True)
        elif b["level"] == 0 and not b["loosened"] and steps >= CF4_LOOSEN_STEPS and h < CF4_LOOSEN_HANDOFF:
            b["levels"] = [CF4_LOOSE] + b["levels"]; b["loosened"] = True
            b["level_log"].append((env.common_step_counter, CF4_LOOSE, round(h, 3), round(p, 3)))
            b["lvl_steps0"] = env.common_step_counter; b["lvl_eps"] = 0; b["hist_h"] = []; b["hist_p"] = []
            print(f"[CF4 curriculum] step {env.common_step_counter}: collapse at the first level (hand-off {h:.3f}) -> loosened to "
                  f"{CF4_LOOSE * 100:.0f} cm", flush=True)
    return b["levels"][b["level"]] * 100
