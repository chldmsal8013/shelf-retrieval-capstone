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

    def apply_actions(self):
        super().apply_actions()
        # refresh_contacts option of mdp.reset_held_at_pose (off by default, then env._held_refresh does not exist):
        # this term is applied before every physics substep; before the 2nd substep after a reset the episode start
        # state is written again
        st = getattr(self._env, "_held_refresh", None)
        if st is None:
            return
        pend = st["n"] >= 0
        if not bool(pend.any()):
            return
        st["n"][pend] += 1
        ids = torch.nonzero(st["n"] == 2)[:, 0]
        if len(ids) > 0:
            robot = self._env.scene[st["robot"]]
            obj = self._env.scene[st["object"]]
            q = st["q"][ids]
            robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
            obj.write_root_pose_to_sim(st["pose"][ids], env_ids=ids)
            obj.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=self.device), env_ids=ids)
            st["n"][ids] = -1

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


class EpisodeStartRelativeJointPositionAction(JointPositionAction):
    """11-28 (InsertFromHandoff): joint position target = the episode's start joint pose + scale * action (+ offset, normally
    0). The start pose is env._episode_start_q (set by mdp.reset_held_from_states); without it, the joint pose at reset.
    Action 0 holds the arm where the episode started, whatever the hand-off pose was."""

    cfg: "EpisodeStartRelativeJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._start = self._asset.data.joint_pos[:, self._joint_ids].clone()

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        src = getattr(self._env, "_episode_start_q", None)
        q = src if src is not None else self._asset.data.joint_pos
        self._start[ids] = q[ids][:, self._joint_ids]

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._processed_actions = self._processed_actions + self._start


@configclass
class EpisodeStartRelativeJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = EpisodeStartRelativeJointPositionAction
    use_default_offset: bool = False


class AutoReleaseGripperAction(LatchedReleaseJointPositionAction):
    """11-29 (InsertFromHandoff V1): the gripper is taken out of the policy completely (action_dim 0, so the policy outputs
    only the arm). Always the automatic release of LatchedReleaseJointPositionAction (auto_release forced on): held at
    grace_target (closed) during the grace steps and until the first step after them with the gear within band_max_xy of
    the axis, root z in [band_z_min, band_z_max] and tilt < auto_max_tilt_deg; then open_target for the rest of the episode.
    Also keeps, for a release-quality reward, the gear state on the latch step: _just_latched (latched on this env step) and
    _rel_state (xy m, tilt deg, linear speed m/s, angular speed rad/s)."""

    cfg: "AutoReleaseGripperActionCfg"

    def __init__(self, cfg, env):
        self._no_input = False  # buffers are allocated with the joint count, then the term takes no input
        super().__init__(cfg, env)
        self._no_input = True
        self._zero_in = torch.zeros(self.num_envs, self._num_joints, device=self.device)
        self._just_latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._rel_state = torch.zeros(self.num_envs, 4, device=self.device)

    @property
    def action_dim(self) -> int:
        return 0 if getattr(self, "_no_input", False) else super().action_dim

    def process_actions(self, actions: torch.Tensor):
        obj = self._env.scene[self.cfg.object_name]
        p = obj.data.root_pos_w - self._env.scene.env_origins
        q = obj.data.root_quat_w
        st = torch.stack([
            torch.norm(p[:, :2] - self._peg, dim=1),
            torch.rad2deg(torch.acos((1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0))),
            torch.norm(obj.data.root_lin_vel_w, dim=1), torch.norm(obj.data.root_ang_vel_w, dim=1)], 1)
        before = self._latched.clone()
        super().process_actions(self._zero_in)
        self._just_latched = self._latched & ~before
        self._rel_state = torch.where(self._just_latched[:, None], st, self._rel_state)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._just_latched[ids] = False
        self._rel_state[ids] = 0.0


@configclass
class AutoReleaseGripperActionCfg(LatchedReleaseJointPositionActionCfg):
    class_type: type[ActionTerm] = AutoReleaseGripperAction
    auto_release: bool = True


class ClampedStartShiftJointPositionAction(JointPositionAction):
    """12-01 (InsertFromBridge-Large-V1): joint position target = offset + shift + scale * action (then the usual clip), with
    shift = start q - clamp(start q, core_lo, core_hi), fixed per episode. The start pose is env._episode_start_q (set by
    mdp.reset_held_from_states). Inside the core box shift = 0, i.e. exactly the absolute frame of V0 (model_5700); a start
    pose outside it (e.g. the reorient hand-over, wrist 3 ~3 rad away) moves the frame by the part outside the box, so
    action 0 does not swing the arm to the bridge-end configuration."""

    cfg: "ClampedStartShiftJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._lo = torch.tensor(cfg.core_lo, device=self.device)
        self._hi = torch.tensor(cfg.core_hi, device=self.device)
        self._shift = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        src = getattr(self._env, "_episode_start_q", None)
        q = (src if src is not None else self._asset.data.joint_pos)[ids][:, self._joint_ids]
        self._shift[ids] = q - torch.minimum(torch.maximum(q, self._lo), self._hi)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions = self._raw_actions * self._scale + self._offset + self._shift
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1])


@configclass
class ClampedStartShiftJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = ClampedStartShiftJointPositionAction
    core_lo: tuple = (-1e9,) * 6
    core_hi: tuple = (1e9,) * 6
