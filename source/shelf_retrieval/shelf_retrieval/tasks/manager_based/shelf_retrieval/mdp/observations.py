# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """The position of the object in the robot's root frame."""
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    object_pos_w = object.data.root_pos_w[:, :3]
    object_pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, object_pos_w)
    return object_pos_b
def target_color_onehot(env: ManagerBasedRLEnv) -> torch.Tensor:
    """target_color command(0 또는 1)를 (num_envs, 2) 원-핫 텐서로 변환."""
    target_color = env.command_manager.get_command("target_color")
    return F.one_hot(target_color, num_classes=2).float()

def object_peg_xy_offset(
    env: ManagerBasedRLEnv,
    peg_xy: tuple[float, float],
    scale: float = 100.0,
    clip: float = 5.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Gear xy minus the peg axis xy (env frame), times `scale`, clipped to +-clip (scale 100: 1 = 1 cm, so a 3 mm
    offset reads 0.3 instead of a mm-scale difference of two ~0.6 m positions)."""
    obj: RigidObject = env.scene[object_cfg.name]
    off = obj.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2] - torch.tensor(peg_xy, device=env.device)
    return torch.clamp(off * scale, -clip, clip)


def object_axis_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Unit vector of the object's z axis (gear axis) in the robot's root frame, (num_envs, 3). Sign-dependent
    (upside-down gear -> z ~ -1); flat gear -> (0, 0, 1). Added 11-26 for the large-gear carry env."""
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    ez = torch.zeros(env.num_envs, 3, device=env.device); ez[:, 2] = 1.0
    axis_w = quat_apply(obj.data.root_quat_w, ez)
    return quat_apply_inverse(robot.data.root_quat_w, axis_w)
