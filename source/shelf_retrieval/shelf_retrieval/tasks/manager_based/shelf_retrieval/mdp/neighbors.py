"""CarryNeighbors-Large (12-02, experiments/2026-12-02_neighbors.md): the large carry with the medium and small gears lying on the
shelf-1 floor (layout C of experiments/seq_prep), penalised / ended when it pushes or tips them.

State per env (env._nb): start xy of each neighbour (set by the reset event), cached per step: horizontal displacement from the
start and tilt from upright. The termination manager runs before the reward manager, so both see the same step.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# layout C (experiments/seq_prep/multi_carry.py), env frame: large / small in front, medium at the back
NB_LAYOUT_C = {"object": (0.725, -0.080), "gear_medium": (0.775, 0.005), "gear_small": (0.725, 0.090)}
NB_NAMES = ("gear_medium", "gear_small")
NB_PEN_FROM = 0.010  # displacement where the shaping cost starts (m)
NB_PEN_FULL = 0.030  # ... and reaches 1
NB_TERM_DISP = 0.030  # episode ends (one-time penalty) when a neighbour moved more than this (m) ...
NB_TERM_TILT = 30.0  # ... or tipped more than this (deg)


def _tilt_deg(q: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.acos((1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)).clamp(-1, 1)))


def _buf(env: ManagerBasedRLEnv) -> dict:
    b = getattr(env, "_nb", None)
    if b is None or b["p0"].shape[0] != env.num_envs:
        n, k, dev = env.num_envs, len(NB_NAMES), env.device
        b = {"p0": torch.zeros(n, k, 2, device=dev), "disp": torch.zeros(n, k, device=dev), "tilt": torch.zeros(n, k, device=dev),
             "maxdisp": torch.zeros(n, k, device=dev), "maxtilt": torch.zeros(n, k, device=dev), "step": -1, "last": {}}
        env._nb = b
    return b


def nb_reset_layout(env: ManagerBasedRLEnv, env_ids: torch.Tensor, z: float, jitter: float = 0.01, yaw_deg: float = 15.0):
    """Reset event: the carried gear ("object") and both neighbours at their layout-C xy + U(+-jitter), yaw U(+-yaw_deg), at rest,
    height z (the floor gear spawn height); stores the neighbours' start xy."""
    b = _buf(env)
    for key in ("maxdisp", "maxtilt"):  # snapshot of the finished episodes for eval scripts
        if key not in b["last"]:
            b["last"][key] = b[key].clone()
        b["last"][key][env_ids] = b[key][env_ids]
    ids = env_ids.to(env.device); n = len(ids)
    for j, name in enumerate(("object",) + NB_NAMES):
        x, y = NB_LAYOUT_C[name]
        pos = torch.tensor([x, y, z], device=env.device).repeat(n, 1)
        pos[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * jitter
        yaw = (torch.rand(n, device=env.device) * 2 - 1) * math.radians(yaw_deg)
        quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], 1)
        obj = env.scene[name]
        obj.write_root_pose_to_sim(torch.cat([pos + env.scene.env_origins[ids], quat], 1), env_ids=ids)
        obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=ids)
        if j > 0:
            b["p0"][ids, j - 1] = pos[:, :2]
    b["disp"][ids] = 0.0; b["tilt"][ids] = 0.0; b["maxdisp"][ids] = 0.0; b["maxtilt"][ids] = 0.0


def _nb_state(env: ManagerBasedRLEnv) -> dict:
    b = _buf(env)
    if b["step"] == env.common_step_counter:
        return b
    for j, name in enumerate(NB_NAMES):
        o = env.scene[name]
        p = o.data.root_pos_w - env.scene.env_origins
        b["disp"][:, j] = (p[:, :2] - b["p0"][:, j]).norm(dim=1)
        b["tilt"][:, j] = _tilt_deg(o.data.root_quat_w)
    b["maxdisp"] = torch.maximum(b["maxdisp"], b["disp"]); b["maxtilt"] = torch.maximum(b["maxtilt"], b["tilt"])
    b["step"] = env.common_step_counter
    return b


def nb_disturbed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Termination: a neighbour moved > NB_TERM_DISP or tipped > NB_TERM_TILT."""
    b = _nb_state(env)
    return ((b["disp"] > NB_TERM_DISP) | (b["tilt"] > NB_TERM_TILT)).any(1)


def nb_disturb_event(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 / step_dt on the termination step (negative weight = one-time penalty)."""
    return nb_disturbed(env).float() / env.step_dt


def nb_push_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Per step, summed over the neighbours: displacement ramp 0 at NB_PEN_FROM -> 1 at NB_PEN_FULL, plus tilt / NB_TERM_TILT
    (both clipped to 1). Use with a negative weight."""
    b = _nb_state(env)
    d = ((b["disp"] - NB_PEN_FROM) / (NB_PEN_FULL - NB_PEN_FROM)).clamp(0, 1)
    t = (b["tilt"] / NB_TERM_TILT).clamp(0, 1)
    return (d + t).sum(1)
