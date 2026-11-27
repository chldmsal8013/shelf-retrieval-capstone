"""Reset events specific to the shelf-retrieval tasks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_GRIPPER_JOINTS = ["finger_joint", "right_outer_knuckle_joint", "left_inner_finger_joint", "right_inner_finger_joint",
                   "left_inner_finger_knuckle_joint", "right_inner_finger_knuckle_joint"]
_GRIPPER_SIGNS = [1.0, 1.0, -1.0, 1.0, -1.0, -1.0]


def reset_held_at_pose(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    poses_file: str,
    finger_pos: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    band_poses_file: str | None = None,
    band_frac: float = 0.0,
):
    """Start each episode with the gear already in the hand: one of the precomputed poses in poses_file (JSON list of
    {"q": 6 arm joints, "gear": gear position (env frame), "gear_quat": (w, x, y, z)}) per env, gripper joints closed
    to finger_pos on the gear, all velocities 0. Run after the default scene / object resets.
    band_poses_file / band_frac: each env instead starts from a pose in band_poses_file with probability band_frac
    (same format; e.g. the gear already centred on the axle in the release band)."""
    if not hasattr(env, "_held_start_poses"):
        P = json.load(open(poses_file))
        env._held_start_poses = (
            torch.tensor([p["q"] for p in P], device=env.device),
            torch.tensor([p["gear"] for p in P], device=env.device),
            torch.tensor([p["gear_quat"] for p in P], device=env.device),
        )
    if band_poses_file and band_frac > 0.0 and not hasattr(env, "_held_band_poses"):
        B = json.load(open(band_poses_file))
        env._held_band_poses = (
            torch.tensor([p["q"] for p in B], device=env.device),
            torch.tensor([p["gear"] for p in B], device=env.device),
            torch.tensor([p["gear_quat"] for p in B], device=env.device),
        )
    Q, G, GQ = env._held_start_poses
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    k = torch.randint(0, Q.shape[0], (len(env_ids),), device=env.device)
    q_arm, g_pos, g_quat = Q[k], G[k], GQ[k]
    if band_poses_file and band_frac > 0.0:
        QB, GB, GQB = env._held_band_poses
        use = torch.rand(len(env_ids), device=env.device) < band_frac
        kb = torch.randint(0, QB.shape[0], (len(env_ids),), device=env.device)
        q_arm = torch.where(use[:, None], QB[kb], q_arm)
        g_pos = torch.where(use[:, None], GB[kb], g_pos)
        g_quat = torch.where(use[:, None], GQB[kb], g_quat)
    q = robot.data.default_joint_pos[env_ids].clone()
    q[:, :6] = q_arm
    gj = robot.find_joints(_GRIPPER_JOINTS, preserve_order=True)[0]
    q[:, gj] = finger_pos * torch.tensor(_GRIPPER_SIGNS, device=env.device)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
    robot.set_joint_position_target(q, env_ids=env_ids)
    pose = torch.cat([g_pos + env.scene.env_origins[env_ids], g_quat], dim=1)
    obj.write_root_pose_to_sim(pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids)
