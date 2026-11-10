# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted(
    env: ManagerBasedRLEnv, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """Reward the agent for lifting the object above the minimal height."""
    object: RigidObject = env.scene[object_cfg.name]
    return torch.where(object.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)


def object_is_lifted_sustained(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    min_steps: int,
    max_ee_distance: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    left_contact_sensor_name: str = "left_finger_contact",
    right_contact_sensor_name: str = "right_finger_contact",
    min_contact_force: float = 0.05,
) -> torch.Tensor:
    """Reward held only after the object stays above `minimal_height` AND near the end-effector
    AND in contact with at least one finger, for `min_steps` consecutive control steps.

    `object_is_lifted` alone fires on height only. In this task the object's resting height
    (see the object RigidObjectCfg init_state, z=0.055) is already slightly above the bonus
    threshold used elsewhere (minimal_height=0.05), so a height-only check can be nearly always
    true even for an untouched object -- adding an EE-proximity requirement and a consecutive-step
    streak rules out that case and rejects momentary contact bounces, which decay within a step or
    two once contact ends. The streak buffer is lazily attached to `env`; it self-resets on episode
    reset because right after reset the EE is at the fixed home pose (far from the newly-sampled
    object position), so `held` is False on the first post-reset step -- no explicit reset hook needed.

    [FIX] 2026-09-07: height+EE-proximity alone doesn't require the object to actually be
    touched. Live diagnostic on the iter-20500 checkpoint (grasp_contact_bonus stuck at 0.0000
    for 20000+ iterations despite this bonus firing regularly) showed force on both finger
    contact sensors reading exactly 0.0000 against the object *while the object was airborne and
    within max_ee_distance* -- i.e. the policy was satisfying this term by knocking/flinging the
    cube near the EE, not by holding it; a real touch (35.9N, against something else) preceded
    the airborne window but had already ended by the time `held` would have fired. Ballistic
    flight has zero object-finger contact force throughout, by construction, so requiring
    *current-step* contact from at least one finger closes this loophole without reproducing
    grasp_contact_bonus's much stricter bilateral condition (both fingers >= force_threshold
    simultaneously) -- that bonus targets grasp *quality*, this one only needs to rule out
    "untouched". min_contact_force=0.05N sits far below grasp_contact_reward's force_threshold
    (0.5N, tuned for "confident bilateral squeeze") and 700x below the 35.9N contact force
    actually measured live -- enough margin over sensor/solver noise (measured exactly 0.0 when
    truly untouched) without approaching a "real grip" bar this term isn't meant to enforce.
    Uses OR (either finger), not AND: this only needs to prove the object is being influenced by
    the gripper, not that both sides are engaged -- that stricter bar stays grasp_contact_bonus's
    job.
    """
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    left_sensor: ContactSensor = env.scene.sensors[left_contact_sensor_name]
    right_sensor: ContactSensor = env.scene.sensors[right_contact_sensor_name]
    object_pos_w = object.data.root_pos_w
    ee_pos_w = ee_frame.data.target_pos_w[..., 0, :]
    ee_distance = torch.norm(object_pos_w - ee_pos_w, dim=1)

    left_force = torch.norm(left_sensor.data.force_matrix_w.view(env.num_envs, 3), dim=-1)
    right_force = torch.norm(right_sensor.data.force_matrix_w.view(env.num_envs, 3), dim=-1)
    finger_contact = (left_force > min_contact_force) | (right_force > min_contact_force)

    held = (object_pos_w[:, 2] > minimal_height) & (ee_distance < max_ee_distance) & finger_contact

    if not hasattr(env, "_lift_streak_buf") or env._lift_streak_buf.shape[0] != env.num_envs:
        env._lift_streak_buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    env._lift_streak_buf = torch.where(
        held, env._lift_streak_buf + 1, torch.zeros_like(env._lift_streak_buf)
    )
    return (env._lift_streak_buf >= min_steps).float()


def grasp_proximity_reward(
    env: ManagerBasedRLEnv,
    max_distance: float,
    gripper_close_range: tuple[float, float],
    max_object_speed: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    gripper_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["finger_joint"]),
) -> torch.Tensor:
    """Shaping reward for grasp *mechanics*, separate from the lift outcome.

    Fires (1.0) when all three hold simultaneously, else 0.0:
      1. object is within `max_distance` of the EE (near enough to be between the fingers)
      2. `finger_joint` position is inside `gripper_close_range` (partially-to-mostly closed,
         not wide open and not slammed fully shut on nothing)
      3. object linear speed is below `max_object_speed` (resting/held steady, not being
         knocked around)

    Unlike `object_is_lifted_sustained` this doesn't require height, so it can reward "fingers
    closed around the object, holding it still on the table" as a distinct, earlier skill from
    "lift it" -- meant to bridge the gap noted in Play mode: the policy learned to reach and curl
    upward without ever closing the gripper around the cube.

    `gripper_cfg.joint_ids` is resolved by name via the manager (matches the `joint_deviation_l1`
    pattern used elsewhere in this task) -- no hardcoded joint index.
    """
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    robot: Articulation = env.scene[gripper_cfg.name]

    object_pos_w = object.data.root_pos_w
    ee_pos_w = ee_frame.data.target_pos_w[..., 0, :]
    ee_distance = torch.norm(object_pos_w - ee_pos_w, dim=1)

    finger_pos = robot.data.joint_pos[:, gripper_cfg.joint_ids[0]]
    gripper_closed = (finger_pos > gripper_close_range[0]) & (finger_pos < gripper_close_range[1])

    object_speed = torch.norm(object.data.root_lin_vel_w, dim=1)

    close_enough = ee_distance < max_distance
    stable = object_speed < max_object_speed

    return (close_enough & gripper_closed & stable).float()


def grasp_contact_reward(
    env: ManagerBasedRLEnv,
    force_threshold: float,
    max_object_speed: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    left_contact_sensor_name: str = "left_finger_contact",
    right_contact_sensor_name: str = "right_finger_contact",
) -> torch.Tensor:
    """Bilateral-contact grasp detection, replacing the exploitable `grasp_proximity_reward` heuristic.

    2026-09-04: 30000iter 실측(peak bonus 0.88, grasp>0.01 82회)에서 Play mode 관찰 결과 정책이 실제
    grasp 대신 "밀어서 정지시키기(pushing)"를 학습함. `grasp_proximity_reward`의 `max_object_speed`
    조건(물체가 안 움직이면 통과)은 "잡혀서 정지"와 "밀려서 벽/테이블에 눌려 정지"를 구별 못 함 --
    두 경우 다 물체 속도가 0에 가까워짐. 이 함수는 그 대신 왼쪽/오른쪽 finger 각각에 붙인
    `ContactSensorCfg`(object 필터)의 실측 접촉력을 사용, "양쪽 finger가 동시에 물체에 힘을 가하고
    있음"을 요구함 -- 한쪽에서 미는 동작은 원천적으로 한쪽 finger에서만 힘이 잡히므로 이 조건을
    만족할 수 없음. dexsuite_kuka_allegro의 `contacts()` 패턴(다중 finger 동시 접촉 요구)을 그대로
    이식.

    Fires (1.0) when both hold simultaneously, else 0.0:
      1. both `left_contact_sensor_name` and `right_contact_sensor_name` report contact force
         magnitude above `force_threshold` against `object_cfg` (bilateral squeeze, not one-sided push)
      2. object linear speed is below `max_object_speed` (held steady, not being knocked around)
    """
    object: RigidObject = env.scene[object_cfg.name]
    left_sensor: ContactSensor = env.scene.sensors[left_contact_sensor_name]
    right_sensor: ContactSensor = env.scene.sensors[right_contact_sensor_name]

    left_force = torch.norm(left_sensor.data.force_matrix_w.view(env.num_envs, 3), dim=-1)
    right_force = torch.norm(right_sensor.data.force_matrix_w.view(env.num_envs, 3), dim=-1)
    bilateral_contact = (left_force > force_threshold) & (right_force > force_threshold)

    object_speed = torch.norm(object.data.root_lin_vel_w, dim=1)
    stable = object_speed < max_object_speed

    return (bilateral_contact & stable).float()


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent for reaching the object using tanh-kernel."""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # Target object position: (num_envs, 3)
    cube_pos_w = object.data.root_pos_w
    # End-effector position: (num_envs, 3)
    ee_w = ee_frame.data.target_pos_w[..., 0, :]
    # Distance of the end-effector to the object: (num_envs,)
    object_ee_distance = torch.norm(cube_pos_w - ee_w, dim=1)

    return 1 - torch.tanh(object_ee_distance / std)


def object_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for tracking the goal pose using tanh-kernel."""
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    # compute the desired position in the world frame
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
    # distance of the end-effector to the object: (num_envs,)
    distance = torch.norm(des_pos_w - object.data.root_pos_w, dim=1)
    # rewarded if the object is lifted above the threshold
    return (object.data.root_pos_w[:, 2] > minimal_height) * (1 - torch.tanh(distance / std))


def object_is_lifted_target_aware(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    distractor_cfg: SceneEntityCfg = SceneEntityCfg("distractor"),
) -> torch.Tensor:
    """target_color command에 따라 object 또는 distractor 중 실제 target인 쪽의 높이를 보고 lift 여부 판단."""
    target_color = env.command_manager.get_command("target_color")  # (num_envs,), 0=red(object) or 1=blue(distractor)
    object: RigidObject = env.scene[object_cfg.name]
    distractor: RigidObject = env.scene[distractor_cfg.name]

    object_height = object.data.root_pos_w[:, 2]
    distractor_height = distractor.data.root_pos_w[:, 2]

    target_height = torch.where(target_color == 0, object_height, distractor_height)

    return torch.where(target_height > minimal_height, 1.0, 0.0)


def object_ee_distance_target_aware(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    distractor_cfg: SceneEntityCfg = SceneEntityCfg("distractor"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """target_color command에 따라 object 또는 distractor 중 실제 target인 쪽까지의 거리로 reaching reward 계산."""
    target_color = env.command_manager.get_command("target_color")
    object: RigidObject = env.scene[object_cfg.name]
    distractor: RigidObject = env.scene[distractor_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    ee_w = ee_frame.data.target_pos_w[..., 0, :]

    object_dist = torch.norm(object.data.root_pos_w - ee_w, dim=1)
    distractor_dist = torch.norm(distractor.data.root_pos_w - ee_w, dim=1)

    target_dist = torch.where(target_color == 0, object_dist, distractor_dist)

    return 1 - torch.tanh(target_dist / std)


# ======================= reward v2: grasp-aware terms =======================
# [reward v2.1] 2026-10-29: grasp checks now require the condition to persist (leaky streak).
# Analysis: experiments/2026-10-29_grasp_check_design.txt (model_999, 200 episodes). Under v2,
# 34.5% of the lifting reward went to knocks/bounces (gear airborne < 10 steps) while only 21% of
# steps inside real holds were rewarded. Single-step checks (finger speed, gear/relative velocity,
# finger tracking error) could not tell a knock from a hold (AUC ~0.5) because the policy's hand
# chatters while holding, so v2.1 gates on persistence instead.
#   v2   : finger 0.30~0.70 & |finger vel| < 2.0 & dist < 0.07          (single step)
#   v2.1 : finger 0.30~0.70 & dist < 0.10, true now AND leaky streak >= 10 steps
# - The finger-speed check is dropped: the gripper is position-controlled, so the finger also stops
#   mid-range with nothing in it, and real holds were cut by finger chatter (|vel| median 1.1 rad/s).
# - dist is relaxed to 0.10: the gear's root is offset ~2.7 cm from its center, so held gears
#   flickered across 0.07.
# - The lifting term keeps its own streak over (grasp & lifted). Reusing the floor-grasp streak let a
#   gear that popped up right after a floor grasp pass at once (25% of lift reward on knocks in replay;
#   3.3% with the separate streak). See experiments/analysis/an5_v21_cap_sim.py.
# - The streak is capped at 20 so a long earlier hold can't carry over to a later knock.
GRASP_STREAK_STEPS = 10  # control steps (0.2 s) the condition must persist
GRASP_STREAK_LEAK = 2  # on a failed step the streak drops by this instead of resetting to 0
GRASP_STREAK_CAP = 20  # upper bound of the streak


def _gear_grasp_now(
    env: ManagerBasedRLEnv,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    finger_lo: float | None = None,
    finger_hi: float = 0.70,
    max_dist: float = 0.10,
) -> torch.Tensor:
    """Bool mask, single step: finger partly closed and the object near the EE.

    finger_lo defaults to env.cfg.grasp_finger_lo if the env cfg sets it (GearBase large: the large gear is held at a
    smaller finger angle), else 0.30.
    """
    if finger_lo is None:
        finger_lo = getattr(env.cfg, "grasp_finger_lo", 0.30)
    robot = env.scene[finger_cfg.name]
    obj = env.scene[object_cfg.name]
    ee = env.scene[ee_frame_cfg.name]
    fid = robot.find_joints(["finger_joint"])[0][0]
    fpos = robot.data.joint_pos[:, fid]
    dist = torch.norm(obj.data.root_pos_w - ee.data.target_pos_w[:, 0, :], dim=1)
    return (fpos > finger_lo) & (fpos < finger_hi) & (dist < max_dist)


def _persistent(env: ManagerBasedRLEnv, key: str, cond: torch.Tensor) -> torch.Tensor:
    """`cond` now AND a leaky streak of `cond` >= GRASP_STREAK_STEPS. Updated once per control step.

    Several reward terms call this each step, so the result is cached per `key` by
    `env.common_step_counter`. The env computes rewards after incrementing `episode_length_buf` and
    before resetting, so the first call of a new episode sees `episode_length_buf == 1`; the streak
    restarts there.
    """
    if not hasattr(env, "_grasp_streaks"):
        env._grasp_streaks = {}
    st = env._grasp_streaks.get(key)
    step = env.common_step_counter
    if st is not None and st["step"] == step:
        return st["mask"]
    if st is None or st["streak"].shape[0] != env.num_envs:
        st = {"streak": torch.zeros(env.num_envs, dtype=torch.long, device=env.device)}
    streak = torch.where(env.episode_length_buf <= 1, torch.zeros_like(st["streak"]), st["streak"])
    streak = torch.where(cond, streak + 1, streak - GRASP_STREAK_LEAK).clamp(0, GRASP_STREAK_CAP)
    st.update(streak=streak, mask=cond & (streak >= GRASP_STREAK_STEPS), step=step)
    env._grasp_streaks[key] = st
    return st["mask"]


def _gear_grasped(
    env: ManagerBasedRLEnv,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    minimal_height: float | None = None,
) -> torch.Tensor:
    """Bool mask (reward v2.1): the gear is held and the hold has persisted.

    With `minimal_height`, the condition (and its streak) also requires the gear above that height.
    """
    cond = _gear_grasp_now(env, finger_cfg, object_cfg, ee_frame_cfg)
    if minimal_height is None:
        return _persistent(env, "grasp", cond)
    obj = env.scene[object_cfg.name]
    return _persistent(env, f"grasp_lifted_{minimal_height}", cond & (obj.data.root_pos_w[:, 2] > minimal_height))


def object_grasped(
    env: ManagerBasedRLEnv,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """1 while the object is held between the fingers."""
    return _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg).float()


def object_lifted_and_grasped(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """1 only when the object is above minimal_height AND held, both for a sustained streak (v2.1)."""
    return _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg, minimal_height=minimal_height).float()


def object_grasped_and_raised(
    env: ManagerBasedRLEnv,
    rest_height: float,
    min_rise: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """1 while held (same check as object_grasped) AND the object is at least min_rise above rest_height.

    For the gear seated on an axle: fingers pinching or wedged against a gear that stays on the axle pass the
    plain grasp check, so grasp_hold paid for a fake grip. A gear that is really held moves up with the hand.
    """
    obj = env.scene[object_cfg.name]
    grasped = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    raised = obj.data.root_pos_w[:, 2] > rest_height + min_rise
    return (grasped & raised).float()


def ee_axle_centering(
    env: ManagerBasedRLEnv,
    target_xy: tuple[float, float],
    std: float,
    max_ee_z: float,
    max_object_z: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """1 - tanh(xy distance of the EE from target_xy / std), while the EE is low (z < max_ee_z) and the object is
    still on the axle (z < max_object_z); 0 otherwise. Positions are relative to the env origin.

    For the gear seated on an axle: extraction only works with the grasp centred within ~1 cm
    (experiments/2026-11-02_gearbase_gap_analysis.txt). Not used: removed from GearBase after an ablation
    (experiments/2026-11-02_gearbase_precision_finetune.txt). Not gated on the fingers, so closing is not discouraged.
    """
    obj = env.scene[object_cfg.name]
    ee = env.scene[ee_frame_cfg.name]
    org = env.scene.env_origins
    ee_pos = ee.data.target_pos_w[:, 0, :] - org
    d = torch.norm(ee_pos[:, :2] - torch.tensor(target_xy, device=env.device), dim=1)
    active = (ee_pos[:, 2] < max_ee_z) & (obj.data.root_pos_w[:, 2] - org[:, 2] < max_object_z)
    return active.float() * (1.0 - torch.tanh(d / std))


def object_grasp_lift_progress(
    env: ManagerBasedRLEnv,
    rest_height: float,
    max_rise: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held: 0 at rest_height, 1 at rest_height + max_rise (dense signal for lifting)."""
    obj = env.scene[object_cfg.name]
    grasped = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    progress = torch.clamp((obj.data.root_pos_w[:, 2] - rest_height) / max_rise, 0.0, 1.0)
    return grasped.float() * progress


def joint_vel_l2_unless_blowup(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), blowup_term: str = "robot_blowup"
) -> torch.Tensor:
    """Same as ``joint_vel_l2``, but 0 for envs whose ``blowup_term`` termination fired this step.

    Terminations are computed before rewards, so the step that triggers the blow-up reset would otherwise be
    paid a penalty on the exploded joint speeds (-2e3 per step or inf, vs. |reward| < 0.5 on normal steps).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    pen = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    if blowup_term in env.termination_manager.active_terms:
        pen = torch.where(env.termination_manager.get_term(blowup_term), torch.zeros_like(pen), pen)
    return pen


# ======================= place task (gear onto the peg on shelf 2) =======================
# Positions are relative to the env origin. "held" = the v2.1 grasp check with its leaky streak (key "grasp").
# Draft and measured heights: experiments/2026-11-04_place_reward_draft.txt


def _rel_pos(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg) -> torch.Tensor:
    obj: RigidObject = env.scene[object_cfg.name]
    return obj.data.root_pos_w - env.scene.env_origins


def _peg_xy_dist(env: ManagerBasedRLEnv, peg_xy: tuple[float, float], object_cfg: SceneEntityCfg) -> torch.Tensor:
    return torch.norm(_rel_pos(env, object_cfg)[:, :2] - torch.tensor(peg_xy, device=env.device), dim=1)


def place_lifted_and_grasped(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    finger_cfg: SceneEntityCfg,
    peg_xy: tuple[float, float],
    gate_radius: float,
    x_off: float | None = None,
    max_azimuth: float | None = None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """object_lifted_and_grasped, but 0 within gate_radius (xy) of the peg, so lowering onto the peg costs nothing,
    (with x_off) 0 while the gear x >= x_off (inside shelf 1), so holding the gear up in shelf 1 pays nothing, and
    (with max_azimuth) 0 while the gear |azimuth| about the robot base > max_azimuth (behind the robot)."""
    lifted = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg, minimal_height=minimal_height)
    return (lifted & _place_lift_gate(env, peg_xy, gate_radius, x_off, object_cfg, max_azimuth)).float()


def place_grasp_lift_progress(
    env: ManagerBasedRLEnv,
    rest_height: float,
    max_rise: float,
    finger_cfg: SceneEntityCfg,
    peg_xy: tuple[float, float],
    gate_radius: float,
    x_off: float | None = None,
    max_azimuth: float | None = None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """object_grasp_lift_progress, with the same gates as place_lifted_and_grasped."""
    prog = object_grasp_lift_progress(env, rest_height, max_rise, finger_cfg, object_cfg, ee_frame_cfg)
    return prog * _place_lift_gate(env, peg_xy, gate_radius, x_off, object_cfg, max_azimuth).float()


def _place_lift_gate(env, peg_xy, gate_radius, x_off, object_cfg, max_azimuth=None) -> torch.Tensor:
    """True where the lifting terms pay: farther than gate_radius (xy) from the peg, with x_off gear x < x_off, and
    with max_azimuth gear |azimuth| about the robot base <= max_azimuth."""
    ok = _peg_xy_dist(env, peg_xy, object_cfg) >= gate_radius
    p = _rel_pos(env, object_cfg)
    if x_off is not None:
        ok &= p[:, 0] < x_off
    if max_azimuth is not None:
        ok &= torch.atan2(p[:, 1], p[:, 0]).abs() <= max_azimuth
    return ok


def place_carry(
    env: ManagerBasedRLEnv,
    target: tuple[float, float, float],
    std: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held: 1 - tanh(|gear - target| / std) (3D)."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    d = torch.norm(_rel_pos(env, object_cfg) - torch.tensor(target, device=env.device), dim=1)
    return held.float() * (1.0 - torch.tanh(d / std))


def place_carry_staged(
    env: ManagerBasedRLEnv,
    target: tuple[float, float, float],
    waypoint: tuple[float, float, float],
    x_switch: float,
    std: float,
    finger_cfg: SceneEntityCfg,
    inner_std: float | None = None,
    ramp: float = 0.0,
    max_azimuth: float | None = None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held, outside shelf 1 (gear x < x_switch): 1 - tanh(|gear - target| / std).

    Inside (x >= x_switch):
    - inner_std None: d = route length through the opening waypoint, |gear - waypoint| + |waypoint - target|, in the
      same curve, so the gradient points out of the opening instead of diagonally at the side wall.
    - inner_std set: c * (1 - tanh(|gear - waypoint| / inner_std)), a narrow pull toward the opening, scaled by
      c = 1 - tanh(|waypoint - target| / std) (the outer value at the waypoint) so both meet at the waypoint.
    ramp > 0: between x_switch - ramp and x_switch the value blends linearly from outer to inner, so leaving the
    shelf away from the waypoint (e.g. along a side wall) has no step up.
    max_azimuth: 0 while the gear |azimuth| about the robot base > max_azimuth (behind the robot).
    """
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    g = _rel_pos(env, object_cfg)
    t = torch.tensor(target, device=env.device)
    w = torch.tensor(waypoint, device=env.device)
    outer = 1.0 - torch.tanh(torch.norm(g - t, dim=1) / std)
    if inner_std is None:
        inner = 1.0 - torch.tanh((torch.norm(g - w, dim=1) + torch.norm(w - t)) / std)
    else:
        c = 1.0 - torch.tanh(torch.norm(w - t) / std)
        inner = c * (1.0 - torch.tanh(torch.norm(g - w, dim=1) / inner_std))
    if ramp > 0.0:
        s = torch.clamp((x_switch - g[:, 0]) / ramp, 0.0, 1.0)  # 0 at x >= x_switch (inner), 1 at x <= x_switch - ramp
        val = (1.0 - s) * inner + s * outer
    else:
        val = torch.where(g[:, 0] >= x_switch, inner, outer)
    ok = held
    if max_azimuth is not None:
        ok = ok & (torch.atan2(g[:, 1], g[:, 0]).abs() <= max_azimuth)
    return ok.float() * val


def place_peg_align(
    env: ManagerBasedRLEnv,
    peg_xy: tuple[float, float],
    std: float,
    max_xy: float,
    max_z: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held, within max_xy of the peg axis and below max_z: 1 - tanh(xy offset / std)."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    xy = _peg_xy_dist(env, peg_xy, object_cfg)
    active = held & (xy < max_xy) & (_rel_pos(env, object_cfg)[:, 2] < max_z)
    return active.float() * (1.0 - torch.tanh(xy / std))


def place_insert_depth(
    env: ManagerBasedRLEnv,
    peg_xy: tuple[float, float],
    max_xy: float,
    z_top: float,
    z_seat: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held within max_xy of the axis: 0 at z_top, 1 at z_seat (gear root height)."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    active = held & (_peg_xy_dist(env, peg_xy, object_cfg) < max_xy)
    depth = torch.clamp((z_top - _rel_pos(env, object_cfg)[:, 2]) / (z_top - z_seat), 0.0, 1.0)
    return active.float() * depth


def _gear_tilt_cos(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg) -> torch.Tensor:
    """cos of the angle between the gear axis (body z) and world z: 1 - 2(qx^2 + qy^2) for q = (w, x, y, z)."""
    q = env.scene[object_cfg.name].data.root_quat_w
    return 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)


def place_inserted(
    env: ManagerBasedRLEnv,
    peg_xy: tuple[float, float],
    max_xy: float,
    max_z: float,
    max_tilt_deg: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Gear on the axle (xy < max_xy, root z < max_z, tilt < max_tilt_deg), sustained (leaky streak). Not grasp-gated.

    With xy < 2 mm and z < 0.210 the gear bottom is > 1.5 cm below the axle top, which is only possible on the axle.
    """
    import math

    cond = (
        (_peg_xy_dist(env, peg_xy, object_cfg) < max_xy)
        & (_rel_pos(env, object_cfg)[:, 2] < max_z)
        & (_gear_tilt_cos(env, object_cfg) > math.cos(math.radians(max_tilt_deg)))
    )
    return _persistent(env, "place_inserted", cond).float()


def place_waypoint_exit(
    env: ManagerBasedRLEnv,
    x_in: float,
    x_out: float,
    finger_cfg: SceneEntityCfg,
    min_height: float | None = None,
    max_azimuth: float | None = None,
    gate_x: float | None = None,
    max_abs_y: float | None = None,
    gate_x_lo: float = -1.0e6,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Waypoint 1 (leave shelf 1), while held (and, with min_height, gear z > min_height; with max_azimuth, gear
    |azimuth| about the robot base <= max_azimuth, i.e. not behind the robot): 0 at gear x >= x_in, 1 at x <= x_out.
    With gate_x / max_abs_y: 0 while gate_x_lo <= gear x < gate_x (the band around the shelf opening) unless
    |y| < max_abs_y, so only exits through the middle of the opening pay; beyond the band (x < gate_x_lo) it pays
    again whatever y, so heading for the peg afterwards is not penalised."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    p = _rel_pos(env, object_cfg)
    if min_height is not None:
        held = held & (p[:, 2] > min_height)
    if max_azimuth is not None:
        held = held & (torch.atan2(p[:, 1], p[:, 0]).abs() <= max_azimuth)
    if gate_x is not None and max_abs_y is not None:
        band = (p[:, 0] < gate_x) & (p[:, 0] >= gate_x_lo)
        held = held & ~(band & (p[:, 1].abs() >= max_abs_y))
    return held.float() * torch.clamp((x_in - p[:, 0]) / (x_in - x_out), 0.0, 1.0)


def place_centre_in_shelf(
    env: ManagerBasedRLEnv,
    x_in: float,
    half_width: float,
    finger_cfg: SceneEntityCfg,
    min_height: float | None = None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held inside shelf 1 (gear x >= x_in, and z > min_height if set): clamp(1 - |y| / half_width, 0, 1),
    1 on the shelf centre line, falling linearly toward the side walls (keeps the gear off the walls before exit)."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    p = _rel_pos(env, object_cfg)
    ok = held & (p[:, 0] >= x_in)
    if min_height is not None:
        ok = ok & (p[:, 2] > min_height)
    return ok.float() * torch.clamp(1.0 - p[:, 1].abs() / half_width, 0.0, 1.0)


def place_wall_proximity(
    env: ManagerBasedRLEnv,
    x_lo: float,
    x_hi: float,
    y_start: float,
    y_full: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """While held with the gear x in [x_lo, x_hi] (around the shelf-1 opening): 0 at y <= y_start rising linearly to 1
    at y >= y_full (close to the +y side wall). Use with a negative weight."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    p = _rel_pos(env, object_cfg)
    ok = held & (p[:, 0] >= x_lo) & (p[:, 0] <= x_hi)
    return ok.float() * torch.clamp((p[:, 1] - y_start) / (y_full - y_start), 0.0, 1.0)


def place_waypoint_turn(
    env: ManagerBasedRLEnv,
    x_out: float,
    target_azimuth: float,
    finger_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Waypoint 2 (turn toward the peg), while held and out of shelf 1 (gear x < x_out): the gear's azimuth about the
    robot base z axis (= shoulder pan direction; the base sits at the env origin): peaks at 1 at target_azimuth and
    falls linearly to 0 at 0 rad (pick side) and at 2 * target_azimuth (overshoot behind the robot)."""
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    p = _rel_pos(env, object_cfg)
    az = torch.atan2(p[:, 1], p[:, 0])
    shape = 1.0 - (az - target_azimuth).abs() / target_azimuth
    return (held & (p[:, 0] < x_out)).float() * torch.clamp(shape, 0.0, 1.0)


def place_ee_below_floor(
    env: ManagerBasedRLEnv,
    z_min: float,
    ramp: float,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Gripper (EE frame) below the shelf-floor height: 0 at z >= z_min, rising linearly to 1 at z_min - ramp (env
    frame, everywhere). Use with a negative weight."""
    ee = env.scene[ee_frame_cfg.name]
    z = ee.data.target_pos_w[..., 0, 2] - env.scene.env_origins[:, 2]
    return torch.clamp((z_min - z) / ramp, 0.0, 1.0)


def action_accel_l2(env: ManagerBasedRLEnv, num_dims: int = 6) -> torch.Tensor:
    """Squared second difference of the policy actions, sum over the first num_dims (arm) dims:
    |a_t - 2 a_{t-1} + a_{t-2}|^2. Targets step-to-step back-and-forth (jitter) more than steady motion.
    0 for the first 2 steps of an episode (no valid history). Use with a negative weight."""
    a = env.action_manager.action[:, :num_dims]
    p = env.action_manager.prev_action[:, :num_dims]
    pp = getattr(env, "_action_accel_prev2", None)
    if pp is None:
        pp = p.clone()
    val = ((a - 2.0 * p + pp) ** 2).sum(dim=1)
    val = torch.where(env.episode_length_buf <= 2, torch.zeros_like(val), val)
    env._action_accel_prev2 = p.clone()
    return val
