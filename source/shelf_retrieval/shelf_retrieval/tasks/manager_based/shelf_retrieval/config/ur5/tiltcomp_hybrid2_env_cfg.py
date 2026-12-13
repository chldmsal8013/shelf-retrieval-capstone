"""12-06 (user queue to 12-07 13:00, stages J-large / J-medium): Place-InsertTiltComp-HybridLarge-V0 / -HybridMedium-V0 =
Place-InsertFromHybrid-Large-V0 / -Medium-V0 (gear on its axle, start states = the adopted cuRobo planner's end states via SHELF_BRIDGE_STATES;
release rule unchanged) + the same tilt / axis-distance progress rewards and weights as Place-InsertTiltComp-Large-V0 (_add_tiltcomp).
Observations / actions as the adopted hybrid insertion policies: no first-layer change. Not registered by the package;
experiments/day_1207/train_tiltcomp_hybrid2.py registers the ids and runs scripts/rsl_rl/train.py."""
from isaaclab.utils import configclass

from .joint_pos_env_cfg import UR5ShelfRetrievalPlaceInsertFromHybridLargeEnvCfg, UR5ShelfRetrievalPlaceInsertFromHybridMediumEnvCfg
from .tiltcomp_gears_env_cfg import _add_tiltcomp


@configclass
class UR5ShelfRetrievalPlaceInsertTiltCompHybridLargeEnvCfg(UR5ShelfRetrievalPlaceInsertFromHybridLargeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_tiltcomp(self)


@configclass
class UR5ShelfRetrievalPlaceInsertTiltCompHybridMediumEnvCfg(UR5ShelfRetrievalPlaceInsertFromHybridMediumEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_tiltcomp(self)
