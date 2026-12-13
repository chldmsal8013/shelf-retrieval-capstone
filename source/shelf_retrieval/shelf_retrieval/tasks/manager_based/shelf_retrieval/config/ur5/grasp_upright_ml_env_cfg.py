"""12-07 (user: next training, 1st priority): the S-grasp recipe (grasp_upright_env_cfg.py, small: hybrid 31.7 -> 43.5 %) for the medium
and the large gear. Same two extra costs on the gear's CarryFix env (same scene, observations, actions):
  inhand_angle_over   -1.5 x clamp((in-hand angle - 45 deg) / 45 deg, 0, 1) while held and lifted (root z > 0.215, as the CarryFix cost)
  gear_knocked_over   -0.5 per step while the gear is not held, on the shelf floor and tilted more than 30 deg from flat
floor_z 0.25 here (small: 0.23): the medium / large gears are wider, so a gear on its edge has its centre higher.
  Place-CarryFix-Medium-Upright-V0 = Place-CarryFix-V0 (medium; resume CarryFix medium model_4600)
  Place-CarryFix3-Large-Upright-V0 = Place-CarryFix3-Large-V0 (resume CarryFix3 large model_8800)
Not registered by the package; experiments/day_1208/train_grasp_upright_ml.py registers the ids. Pipeline evaluations keep the gear's
CarryFix id (same observations) with the fine-tuned checkpoint."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .grasp_upright_env_cfg import UPRIGHT_INHAND_OVER_W, UPRIGHT_KNOCK_W, gear_knocked_over, inhand_angle_over
from .joint_pos_env_cfg import UR5ShelfRetrievalPlaceCarryFix3LargeEnvCfg, UR5ShelfRetrievalPlaceCarryFixEnvCfg

UPRIGHT_FLOOR_Z_ML = 0.25


def _add_upright(cfg):
    finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
    cfg.rewards.inhand_angle_over = RewTerm(func=inhand_angle_over, weight=UPRIGHT_INHAND_OVER_W, params={"finger_cfg": finger})
    cfg.rewards.gear_knocked_over = RewTerm(func=gear_knocked_over, weight=UPRIGHT_KNOCK_W,
                                            params={"finger_cfg": finger, "floor_z": UPRIGHT_FLOOR_Z_ML})


@configclass
class UR5ShelfRetrievalPlaceCarryFixMediumUprightEnvCfg(UR5ShelfRetrievalPlaceCarryFixEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_upright(self)


@configclass
class UR5ShelfRetrievalPlaceCarryFix3LargeUprightEnvCfg(UR5ShelfRetrievalPlaceCarryFix3LargeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_upright(self)
