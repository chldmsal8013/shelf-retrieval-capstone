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
    refresh_contacts: bool = False,
):
    """Start each episode with the gear already in the hand: one of the precomputed poses in poses_file (JSON list of
    {"q": 6 arm joints, "gear": gear position (env frame), "gear_quat": (w, x, y, z)}) per env, gripper joints closed
    to finger_pos on the gear, all velocities 0. Run after the default scene / object resets.
    band_poses_file / band_frac: each env instead starts from a pose in band_poses_file with probability band_frac
    (same format; e.g. the gear already centred on the axle in the release band).
    refresh_contacts (11-28, default off = old behaviour): when the previous episode ended with the gear still in the
    fingers, PhysX keeps the finger-gear contact pairs through the reset and the first physics step kicks the newly
    placed gear (after a jammed 60 deg-tilt episode: 50 deg in the hand, experiments/reset_check). With this on, the
    start state written here is written again before the 2nd physics substep of the episode
    (LatchedReleaseJointPositionAction.apply_actions), after the contacts have been rebuilt from the new poses."""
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
    if refresh_contacts:
        st = getattr(env, "_held_refresh", None)
        if st is None:
            st = env._held_refresh = {
                "q": robot.data.default_joint_pos.clone(), "pose": torch.zeros(env.num_envs, 7, device=env.device),
                "n": torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device),
                "robot": robot_cfg.name, "object": object_cfg.name,
            }
        st["q"][env_ids] = q
        st["pose"][env_ids] = pose
        st["n"][env_ids] = 0


def reset_held_from_states(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    states_file: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    refresh_contacts: bool = False,
    max_inhand_deg: float | None = None,
):
    """11-28 (InsertFromHandoff): start each episode from a recorded hand-off state of the carry policy
    (experiments/insert_handoff/record: torch file with q (N, 12 joints, all gripper joints as recorded), gear (N, 3 env
    frame), gear_quat (N, 4 w x y z), inhand (N,)). All 12 joints and the gear pose are written as recorded, velocities 0.
    The start joints are kept in env._episode_start_q (for EpisodeStartRelativeJointPositionAction) and the start state's
    in-hand angle in env._episode_start_inhand. refresh_contacts: as reset_held_at_pose (rewrite before the 2nd substep)."""
    if not hasattr(env, "_handoff_states"):
        S = torch.load(states_file, map_location="cpu", weights_only=False)
        keep = torch.ones(len(S["q"]), dtype=torch.bool)
        if max_inhand_deg is not None:
            keep &= S["inhand"] <= max_inhand_deg
        env._handoff_states = tuple(S[k][keep].to(env.device).float() for k in ("q", "gear", "gear_quat", "inhand"))
        env._episode_start_q = env.scene[robot_cfg.name].data.default_joint_pos.clone()
        env._episode_start_inhand = torch.zeros(env.num_envs, device=env.device)
        env._episode_start_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    Q, G, GQ, IH = env._handoff_states
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    k = torch.randint(0, Q.shape[0], (len(env_ids),), device=env.device)
    q = Q[k].clone()
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
    robot.set_joint_position_target(q, env_ids=env_ids)
    pose = torch.cat([G[k] + env.scene.env_origins[env_ids], GQ[k]], dim=1)
    obj.write_root_pose_to_sim(pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids)
    env._episode_start_q[env_ids] = q
    env._episode_start_inhand[env_ids] = IH[k]
    env._episode_start_idx[env_ids] = k
    if refresh_contacts:
        st = getattr(env, "_held_refresh", None)
        if st is None:
            st = env._held_refresh = {
                "q": robot.data.default_joint_pos.clone(), "pose": torch.zeros(env.num_envs, 7, device=env.device),
                "n": torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device),
                "robot": robot_cfg.name, "object": object_cfg.name,
            }
        st["q"][env_ids] = q
        st["pose"][env_ids] = pose
        st["n"][env_ids] = 0
