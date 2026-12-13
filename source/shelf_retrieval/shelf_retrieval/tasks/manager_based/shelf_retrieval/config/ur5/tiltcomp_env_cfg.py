"""12-03 (user item ②): Place-InsertTiltComp-Large-V0, wrist tilt compensation for the large all-RL insertion.

Diagnosis 12-03 (large all-RL, 5 seeds): 67 % of the insertion-stage failures never met the auto-release condition, 93 % of
them with the gear tilted >= 10 deg in the hand. This env = Place-InsertFromBridge-Large-V0 (absolute arm frame, 3-axle base,
auto release unchanged: grace 18, xy < 4 mm, root z 0.326-0.340, tilt < 10 deg; observations 45 / actions 6, so model_5700
loads as is) + two progress rewards:
  - tiltcomp_upright: phi = 1 - min(tilt, 60 deg) / 60 deg, tilt = gear axis vs world z;
  - tiltcomp_axis_xy: phi = 1 - min(xy, 20 mm) / 20 mm, xy = gear root distance to the axle axis.
Both in progress form (mdp.rewards._progress, gamma 1): + while the angle / distance shrinks, - while it grows, 0 holding still.
Observation: the gear axis in the robot root frame (the tilt vector) is already input 42-44 (CarryFix style, appended in
InsertFromBridge-Large-V0), so no first-layer extension is needed.

Not registered by the package (config/ur5/__init__.py is unchanged): experiments/day_1206/train_tiltcomp.py registers the id and
runs scripts/rsl_rl/train.py. Held-out evals use Place-InsertFromBridge-Large-V0 (same scene, observations, actions, release).
"""
import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ...mdp import rewards as _rw
from .joint_pos_env_cfg import UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg

# reward weights (x dt 0.02): a turn from 40 to 5 deg gives 0.58 x 1500 x 0.02 = 17.5 per episode, centring from 20 to 2 mm
# 0.9 x 1000 x 0.02 = 18; a seated step pays 100 x 0.02 = 2 and a drop costs -20
TILTCOMP_TILT_W = 1500.0
TILTCOMP_TILT_MAX_DEG = 60.0
TILTCOMP_XY_W = 1000.0
TILTCOMP_XY_MAX = 0.020


def tiltcomp_upright(env, max_deg: float = 60.0, progress: float | None = 1.0, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    q = env.scene[object_cfg.name].data.root_quat_w
    tilt = torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
    return _rw._progress(env, "tiltcomp_upright", 1.0 - tilt.clamp(max=max_deg) / max_deg, progress)


def tiltcomp_axis_xy(env, peg_xy: tuple[float, float] = (0.0, 0.62), max_xy: float = 0.02, progress: float | None = 1.0,
                     object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    xy = torch.norm(p[:, :2] - torch.tensor(peg_xy, device=p.device), dim=1)
    return _rw._progress(env, "tiltcomp_axis_xy", 1.0 - xy.clamp(max=max_xy) / max_xy, progress)


@configclass
class UR5ShelfRetrievalPlaceInsertTiltCompLargeEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg):
    """Place-InsertFromBridge-Large-V0 + tilt / axis-distance progress rewards (module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        peg = tuple(self.actions.gripper_action.peg_xy)
        self.rewards.tiltcomp_upright = RewTerm(func=tiltcomp_upright, weight=TILTCOMP_TILT_W, params={"max_deg": TILTCOMP_TILT_MAX_DEG})
        self.rewards.tiltcomp_axis_xy = RewTerm(func=tiltcomp_axis_xy, weight=TILTCOMP_XY_W, params={"peg_xy": peg, "max_xy": TILTCOMP_XY_MAX})
