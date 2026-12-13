"""12-04 (user stage J): Place-InsertTiltComp-HybridSmall-V0 = Place-InsertFromHybrid-Small-V0 (small gear on its axle, start states = the
v2 cuRobo planner's end states, SHELF_BRIDGE_STATES; 0.5 s opening ramp; release rule unchanged) + the same tilt / axis-distance progress
rewards and weights as Place-InsertTiltComp-Large-V0 (tiltcomp_env_cfg.py). Observations 45 / actions 6 as model_14750: no first-layer
change. Not registered by the package; experiments/day_1206/train_tiltcomp_hybrid.py registers the id and runs scripts/rsl_rl/train.py."""
from isaaclab.utils import configclass

from .joint_pos_env_cfg import UR5ShelfRetrievalPlaceInsertFromHybridSmallEnvCfg
from .tiltcomp_gears_env_cfg import _add_tiltcomp


@configclass
class UR5ShelfRetrievalPlaceInsertTiltCompHybridSmallEnvCfg(UR5ShelfRetrievalPlaceInsertFromHybridSmallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_tiltcomp(self)
