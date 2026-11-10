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
