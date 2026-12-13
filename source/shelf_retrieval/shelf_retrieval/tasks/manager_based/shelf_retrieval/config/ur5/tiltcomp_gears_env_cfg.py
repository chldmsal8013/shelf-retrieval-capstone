"""12-03 (user stage I): Place-InsertTiltComp-Medium-V0 / -Small-V0 = Place-InsertFromBridge-Medium-V0 / -Small-V0 (gear on its own
axle, start states = the gear Reorient's hand-over states experiments/gear_<g>/record/switch_train.pt, release rule unchanged) + the
same tilt / axis-distance progress rewards and weights as Place-InsertTiltComp-Large-V0 (tiltcomp_env_cfg.py).
Observations 45 / actions 6 as the medium model_8800 and small model_9000 (gear axis already input 42-44): no first-layer change.
Not registered by the package; experiments/day_1206/train_tiltcomp_gears.py registers the ids and runs scripts/rsl_rl/train.py."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from .joint_pos_env_cfg import UR5ShelfRetrievalPlaceInsertFromBridgeMediumEnvCfg, UR5ShelfRetrievalPlaceInsertFromBridgeSmallEnvCfg
from .tiltcomp_env_cfg import (TILTCOMP_TILT_MAX_DEG, TILTCOMP_TILT_W, TILTCOMP_XY_MAX, TILTCOMP_XY_W, tiltcomp_axis_xy,
                               tiltcomp_upright)


def _add_tiltcomp(cfg):
    peg = tuple(cfg.actions.gripper_action.peg_xy)
    cfg.rewards.tiltcomp_upright = RewTerm(func=tiltcomp_upright, weight=TILTCOMP_TILT_W, params={"max_deg": TILTCOMP_TILT_MAX_DEG})
    cfg.rewards.tiltcomp_axis_xy = RewTerm(func=tiltcomp_axis_xy, weight=TILTCOMP_XY_W, params={"peg_xy": peg, "max_xy": TILTCOMP_XY_MAX})


@configclass
class UR5ShelfRetrievalPlaceInsertTiltCompMediumEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeMediumEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_tiltcomp(self)


@configclass
class UR5ShelfRetrievalPlaceInsertTiltCompSmallEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeSmallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_tiltcomp(self)
