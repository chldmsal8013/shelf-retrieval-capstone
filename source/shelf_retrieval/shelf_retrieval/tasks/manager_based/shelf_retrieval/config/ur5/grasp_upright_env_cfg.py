"""12-07 (user stage S-grasp): Place-CarryFix-Small-Upright-V0 = Place-CarryFix-Small-V0 (same scene, observations, actions; resumed from
CarryFix-Small model_6500) with two extra costs, so that the small gear is grasped straight (target: fewer hand-offs with the gear 60 deg
or more off the gripper axis, about 41 % with model_6500):
  inhand_angle_over   x clamp((in-hand angle - 45 deg) / 45 deg, 0, 1) while held and lifted (on top of the CarryFix in-hand cost
                      -2.5 x angle / 90): 80 deg in hand now costs -2.2 - 1.2 = -3.4 / step instead of -2.2
  gear_knocked_over   x 1 per step while the gear is not held, still on the shelf floor (root z < 0.23) and tilted more than 30 deg
                      from flat (knocked over / onto its edge before the grasp)
Not registered by the package; experiments/day_1207/train_grasp_upright.py registers the id and runs scripts/rsl_rl/train.py.
The pipeline evaluations keep using the Place-CarryFix-Small-V0 id (same observations) with the fine-tuned checkpoint."""
import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ...mdp.rewards import _gear_grasped, _gear_tilt_cos, _inhand_deg
from .joint_pos_env_cfg import UR5ShelfRetrievalPlaceCarryFixSmallEnvCfg

UPRIGHT_INHAND_OVER_W = -1.5
UPRIGHT_KNOCK_W = -0.5


def inhand_angle_over(env, finger_cfg: SceneEntityCfg, start_deg: float = 45.0, span_deg: float = 45.0, min_height: float = 0.215,
                      object_cfg: SceneEntityCfg = SceneEntityCfg("object"), ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    lifted = env.scene[object_cfg.name].data.root_pos_w[:, 2] > min_height
    x = ((_inhand_deg(env, object_cfg, ee_frame_cfg) - start_deg) / span_deg).clamp(0.0, 1.0)
    return torch.where(held & lifted, x, torch.zeros_like(x))


def gear_knocked_over(env, finger_cfg: SceneEntityCfg, max_tilt_deg: float = 30.0, floor_z: float = 0.23,
                      object_cfg: SceneEntityCfg = SceneEntityCfg("object"), ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    tilt = torch.rad2deg(torch.acos(_gear_tilt_cos(env, object_cfg).abs().clamp(max=1.0)))  # flat either side up = 0
    held = _gear_grasped(env, finger_cfg, object_cfg, ee_frame_cfg)
    on_floor = env.scene[object_cfg.name].data.root_pos_w[:, 2] < floor_z
    return (~held & on_floor & (tilt > max_tilt_deg)).float()


@configclass
class UR5ShelfRetrievalPlaceCarryFixSmallUprightEnvCfg(UR5ShelfRetrievalPlaceCarryFixSmallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
        self.rewards.inhand_angle_over = RewTerm(func=inhand_angle_over, weight=UPRIGHT_INHAND_OVER_W, params={"finger_cfg": finger})
        self.rewards.gear_knocked_over = RewTerm(func=gear_knocked_over, weight=UPRIGHT_KNOCK_W, params={"finger_cfg": finger})
