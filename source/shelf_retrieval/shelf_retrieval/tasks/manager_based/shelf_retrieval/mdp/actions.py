"""Action terms specific to this environment."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass


class EMAJointPositionAction(JointPositionAction):
    """Joint position targets low-pass filtered with an exponential moving average:
    target_t = alpha * (offset + scale * a_t) + (1 - alpha) * target_{t-1}. The first step of each episode is unfiltered."""

    cfg: EMAJointPositionActionCfg

    def __init__(self, cfg: EMAJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._filtered = torch.zeros_like(self._raw_actions)
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        a = self.cfg.alpha
        f = torch.where(self._fresh[:, None], self._processed_actions, a * self._processed_actions + (1.0 - a) * self._filtered)
        self._filtered[:] = f
        self._processed_actions = f
        self._fresh[:] = False

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._fresh[:] = True
        else:
            self._fresh[env_ids] = True


@configclass
class EMAJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = EMAJointPositionAction
    alpha: float = 0.5
    """EMA weight of the newest target (1 = no filtering)."""


class LatchedReleaseJointPositionAction(JointPositionAction):
    """One-way release for a single gripper joint: once the (clipped) target goes below `latch_below`, the target is
    held at `open_target` for the rest of the episode. A seat needs the target <= ~0.4 for >= 3-4 consecutive steps
    (notes section 71), which per-step exploration noise practically never produces; with the latch one sample does.

    Logging (env.extras["log"], per batch of finished episodes): where the latch first triggered, by the gear position
    at that step: Latch/in_band (within band_max_xy of the axis, root z in [band_z_min, band_z_max]), Latch/centred_above
    (within band_max_xy, z above the band), Latch/away (anything else), Latch/none (never triggered); Latch/seated (gear seated at any step: xy < 2 mm,
    root z < seat_z_max) and Latch/seated_after_band_latch."""

    cfg: LatchedReleaseJointPositionActionCfg

    def __init__(self, cfg: LatchedReleaseJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._where = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 0 none, 1 band, 2 above, 3 away
        self._peg = torch.tensor(cfg.peg_xy, device=self.device)
        self._seated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._latch_t = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # episode step of the latch

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        obj = self._env.scene[self.cfg.object_name]
        p = obj.data.root_pos_w - self._env.scene.env_origins
        # seated at any step of the episode (the place_inserted geometry: xy < 2 mm, root z < seat_z_max)
        self._seated |= (torch.norm(p[:, :2] - self._peg, dim=1) < 0.002) & (p[:, 2] < self.cfg.seat_z_max)
        # grace period: for the first latch_grace_steps steps of an episode the latch is blocked and the finger target
        # is forced to grace_target (closed), so the gear has to be carried before it can be released
        grace = self._env.episode_length_buf < self.cfg.latch_grace_steps
        # after the grace period, optionally allow the latch only near the axis; blocked steps are held closed too
        if self.cfg.latch_max_xy is not None:
            grace = grace | (torch.norm(p[:, :2] - self._peg, dim=1) >= self.cfg.latch_max_xy)
        if self.cfg.auto_release:
            # automatic release: after the grace period the gripper opens on the first step the gear is aligned
            # (within band_max_xy of the axis, root z in the band, tilt < auto_max_tilt_deg); the policy's gripper
            # output is ignored and the gripper is held closed until then
            q = obj.data.root_quat_w  # (w, x, y, z)
            tilt = torch.rad2deg(torch.acos((1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0)))
            aligned = (
                (torch.norm(p[:, :2] - self._peg, dim=1) < self.cfg.band_max_xy)
                & (p[:, 2] >= self.cfg.band_z_min) & (p[:, 2] <= self.cfg.band_z_max)
                & (tilt < self.cfg.auto_max_tilt_deg)
            )
            new = ~self._latched & ~grace & aligned
            grace = torch.ones_like(grace)
        else:
            new = ~self._latched & ~grace & (self._processed_actions[:, 0] < self.cfg.latch_below)
        if new.any():
            centred = torch.norm(p[:, :2] - self._peg, dim=1) < self.cfg.band_max_xy
            in_band = centred & (p[:, 2] >= self.cfg.band_z_min) & (p[:, 2] <= self.cfg.band_z_max)
            above = centred & (p[:, 2] > self.cfg.band_z_max)
            where = torch.where(in_band, 1, torch.where(above, 2, 3))
            self._where = torch.where(new, where, self._where)
            self._latch_t = torch.where(new, self._env.episode_length_buf, self._latch_t)
            self._latched |= new
        open_tgt = torch.full_like(self._processed_actions[:, 0], self.cfg.open_target)
        if self.cfg.open_ramp_steps > 0:
            # slow opening: from open_ramp_from on the latch step linearly to open_target over open_ramp_steps steps
            fr = ((self._env.episode_length_buf - self._latch_t).float() / self.cfg.open_ramp_steps).clamp(0.0, 1.0)
            open_tgt = self.cfg.open_ramp_from + (self.cfg.open_target - self.cfg.open_ramp_from) * fr
        self._processed_actions[:, 0] = torch.where(self._latched, open_tgt, self._processed_actions[:, 0])
        if self.cfg.latch_grace_steps > 0 or self.cfg.latch_max_xy is not None or self.cfg.auto_release:
            self._processed_actions[:, 0] = torch.where(
                grace & ~self._latched, torch.full_like(self._processed_actions[:, 0], self.cfg.grace_target), self._processed_actions[:, 0]
            )

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        log = getattr(self._env, "extras", {}).get("log")
        if log is not None:
            w = self._where[ids]
            if w.numel() > 0:
                for k, name in enumerate(("none", "in_band", "centred_above", "away")):
                    log[f"Latch/{name}"] = (w == k).float().mean().item()
                sd = self._seated[ids]
                log["Latch/seated"] = sd.float().mean().item()
                log["Latch/seated_after_band_latch"] = (sd & (w == 1)).float().mean().item()
        self._latched[ids] = False
        self._latch_t[ids] = 0
        self._where[ids] = 0
        self._seated[ids] = False


@configclass
class LatchedReleaseJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = LatchedReleaseJointPositionAction
    latch_below: float = 0.4
    """Latch when the clipped target first goes below this (0.4: the widest opening that seats, section 71)."""
    open_target: float = 0.0
    """Target held after the latch (0 = fully open)."""
    open_ramp_steps: int = 0
    """If > 0, after the latch the target goes linearly from open_ramp_from (latch step) to open_target over this many
    steps instead of jumping (0 = jump at once, the old behaviour)."""
    open_ramp_from: float = 0.63
    """Start of the opening ramp (0.63 = finger position holding the small gear)."""
    latch_grace_steps: int = 0
    """Steps at the start of each episode during which the latch is blocked and the target is grace_target (0 = off)."""
    grace_target: float = 0.8
    """Finger target during the grace period (0.8 = closed, the clip max)."""
    latch_max_xy: float | None = None
    """If set, the latch is also blocked (target held at grace_target) while the gear is this far or farther from the
    axis in xy (m). None = no xy gate."""
    auto_release: bool = False
    """If True, the policy's gripper output is ignored: the gripper is held at grace_target and latches open by itself
    on the first step after the grace period with the gear within band_max_xy of the axis, root z in
    [band_z_min, band_z_max] and tilt < auto_max_tilt_deg."""
    auto_max_tilt_deg: float = 10.0
    object_name: str = "object"
    peg_xy: tuple[float, float] = (0.0, 0.62)
    band_max_xy: float = 0.004
    band_z_min: float = 0.326
    band_z_max: float = 0.340
    seat_z_max: float = 0.310
