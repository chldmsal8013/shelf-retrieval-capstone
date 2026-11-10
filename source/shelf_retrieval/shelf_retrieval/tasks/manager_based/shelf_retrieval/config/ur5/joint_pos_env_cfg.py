import math
import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg, ArticulationRootPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.markers.config import FRAME_MARKER_CFG
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

FACTORY_ASSET_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Factory"
from ... import mdp
from ...shelf_retrieval_env_cfg import ShelfRetrievalEnvCfg


UR5_ROBOTIQ_CFG = ArticulationCfg(
    spawn=UsdFileCfg(
        usd_path="/home/choi/ur5_robotiq_2f85.usd",
        activate_contact_sensors=False,  # contact sensor 안 쓰므로 끔
        rigid_props=RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "shoulder_pan_joint": 0.0,
            "shoulder_lift_joint": -1.712,
            "elbow_joint": 1.712,
            "wrist_1_joint": -1.571,
            "wrist_2_joint": -1.571,
            "wrist_3_joint": 0.0,
            "finger_joint": 0.0,
            "right_outer_knuckle_joint": 0.0,
            "right_inner_finger_joint": 0.0,
            "right_inner_finger_knuckle_joint": 0.0,
            "left_inner_finger_knuckle_joint": 0.0,
            "left_inner_finger_joint": 0.0,
        },
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
            stiffness=400.0,
            damping=60.0,
        ),
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],
            effort_limit_sim=1650.0,
            velocity_limit_sim=10.0,
            stiffness=17.0,
            damping=1.0,  # raised from 0.2: halves finger jitter from policy's small target fluctuations, no cost to firm-grasp success (see experiments/2026-10-29_gripper_jitter_investigation.txt)
        ),
        "gripper_finger": ImplicitActuatorCfg(
            joint_names_expr=["right_inner_finger_joint", "left_inner_finger_joint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=10.0,
            stiffness=2.0,
            damping=0.01,
        ),
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=["right_outer_knuckle_joint",
                              "right_inner_finger_knuckle_joint",
                              "left_inner_finger_knuckle_joint"],
            effort_limit_sim=1.0,
            velocity_limit_sim=10.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)


@configclass
class UR5ShelfRetrievalEnvCfg(ShelfRetrievalEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.curriculum = None

        self.scene.robot = UR5_ROBOTIQ_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                         "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
            scale=0.5,
            use_default_offset=True,
        )
        self.actions.gripper_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["finger_joint"],
            scale=0.4,
            use_default_offset=False,
            offset=0.4,
            # keep the finger target inside the joint range: targets below the open limit (0) preceded
            # the physics blow-ups seen in later checkpoints (experiments/2026-10-30_checkpoint_sweep.txt)
            clip={"finger_joint": (0.0, 0.8)},
        )

        self.commands.object_pose.body_name = "wrist_3_link"

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"

        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/ur5/base_link",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/ur5/wrist_3_link",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.13]),
                ),
            ],
        )

        # 물체는 씬에서 이미 우리가 정한 크기/위치(reset 범위)로 정의했으니, 여기선 spawn만 지정
        # GearBase disabled for floor-grasp randomization testing (re-enable for axis-extraction task)
        # self.scene.gear_base = AssetBaseCfg(
        #     prim_path="{ENV_REGEX_NS}/GearBase",
        #     spawn=sim_utils.UsdFileCfg(
        #         usd_path=f"{FACTORY_ASSET_DIR}/factory_gear_base.usd",
        #         articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
        #         rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        #         collision_props=sim_utils.CollisionPropertiesCfg(),
        #     ),
        #     init_state=AssetBaseCfg.InitialStateCfg(pos=(0.73, 0.0, 0.20), rot=(1.0, 0.0, 0.0, 0.0)),
        # )

        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.75, 0.0, 0.20], rot=[1, 0, 0, 0]),
            spawn=sim_utils.UsdFileCfg(
                usd_path=f"{FACTORY_ASSET_DIR}/factory_gear_medium.usd",
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=192,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=3666.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                    enable_gyroscopic_forces=True,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.012),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
            ),
        )


@configclass
class UR5ShelfRetrievalPregraspEnvCfg(UR5ShelfRetrievalEnvCfg):
    """Step 2: identical to the home-reset env; ONLY the robot reset pose differs.

    Reset pose = gripper open, EE ~10 cm above the gear (found by the scripted grasp test).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = self.scene.robot.replace(
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                joint_pos={
                    "shoulder_pan_joint": -0.146,
                    "shoulder_lift_joint": -0.895,
                    "elbow_joint": 0.659,
                    "wrist_1_joint": -1.335,
                    "wrist_2_joint": -1.571,
                    "wrist_3_joint": 0.0,
                    "finger_joint": 0.0,
                    "right_outer_knuckle_joint": 0.0,
                    "right_inner_finger_joint": 0.0,
                    "right_inner_finger_knuckle_joint": 0.0,
                    "left_inner_finger_knuckle_joint": 0.0,
                    "left_inner_finger_joint": 0.0,
                },
            )
        )


# ======================= reward v2 tasks =======================
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402


def _apply_reward_v2(cfg):
    """Reward v2: lifting only counts while the gear is held between the fingers."""
    finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
    # the mid-air goal inherited from Lift is irrelevant here and rewards knocking the gear up
    cfg.rewards.object_goal_tracking.weight = 0.0
    cfg.rewards.object_goal_tracking_fine_grained.weight = 0.0
    cfg.rewards.lifting_object = RewTerm(
        func=mdp.object_lifted_and_grasped,
        weight=15.0,
        params={"minimal_height": 0.245, "finger_cfg": finger},
    )
    cfg.rewards.grasp_hold = RewTerm(func=mdp.object_grasped, weight=3.0, params={"finger_cfg": finger})
    cfg.rewards.grasp_lift_progress = RewTerm(
        func=mdp.object_grasp_lift_progress,
        weight=5.0,
        params={"rest_height": 0.195, "max_rise": 0.05, "finger_cfg": finger},
    )


@configclass
class UR5ShelfRetrievalHomeV2EnvCfg(UR5ShelfRetrievalEnvCfg):
    """Home reset + reward v2."""

    def __post_init__(self):
        super().__post_init__()
        _apply_reward_v2(self)


@configclass
class UR5ShelfRetrievalPregraspV2EnvCfg(UR5ShelfRetrievalPregraspEnvCfg):
    """Pre-grasp reset + reward v2."""

    def __post_init__(self):
        super().__post_init__()
        _apply_reward_v2(self)


@configclass
class UR5ShelfRetrievalPregraspV2SmoothEnvCfg(UR5ShelfRetrievalPregraspV2EnvCfg):
    """Floor task + smoother arm motion (11-10, professor feedback): EMA low-pass filter on the arm joint targets
    (alpha 0.5, ~20 ms lag) and a penalty on the second difference of the arm actions. Eval-time EMA 0.5 on model_3625
    (no retraining): arm action change while holding 2.2 -> 0.4, sustained grasp 87.9% -> 82.2% (pooled); this env is
    for fine-tuning with the filter in the loop. Observations unchanged (last_action = raw policy action)."""

    def __post_init__(self):
        super().__post_init__()
        a = self.actions.arm_action
        self.actions.arm_action = mdp.EMAJointPositionActionCfg(
            asset_name=a.asset_name, joint_names=a.joint_names, scale=a.scale,
            use_default_offset=a.use_default_offset, clip=a.clip, alpha=0.5,
        )
        self.rewards.action_accel = RewTerm(func=mdp.action_accel_l2, weight=-0.005, params={"num_dims": 6})


@configclass
class UR5ShelfRetrievalPregraspGearBaseEnvCfg(UR5ShelfRetrievalPregraspV2EnvCfg):
    """Pre-grasp reset + reward v2 + gear pre-inserted on GearBase axis (no pose randomization)."""

    def __post_init__(self):
        super().__post_init__()

        # enable GearBase at the axis-verified position
        self.scene.gear_base = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/GearBase",
            spawn=sim_utils.UsdFileCfg(
                usd_path=f"{FACTORY_ASSET_DIR}/factory_gear_base.usd",
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.73, 0.0, 0.20), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # gear spawns pre-inserted on the medium axis (origin-centroid offset corrected)
        self.scene.object.init_state = RigidObjectCfg.InitialStateCfg(
            pos=[0.7299, 0.0, 0.2025], rot=[1, 0, 0, 0]
        )

        # no pose randomization: a gear seated on an axle is physically fixed in a real shelf
        self.events.reset_object_position.params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0)
        }

        # lift progress starts at the gear's rest height on the axle (spawned at 0.2025, settles to 0.200 within
        # the first step), not the floor-gear 0.195 that paid ~15% of the progress reward for just holding it
        self.rewards.grasp_lift_progress.params["rest_height"] = 0.200

        # grasp_hold only once the gear has moved >= 5 mm up the axle: pinching/wedging a gear that stays on the
        # axle passed the plain grasp check and was farmed (experiments/2026-11-02_gearbase_v21_scratch.txt)
        self.rewards.grasp_hold = RewTerm(
            func=mdp.object_grasped_and_raised,
            weight=3.0,
            params={"rest_height": 0.200, "min_rise": 0.005,
                    "finger_cfg": SceneEntityCfg("robot", joint_names=["finger_joint"])},
        )

        # no axle-centring shaping term: tried (mdp.ee_axle_centering, weight 0.2) and removed after an ablation showed
        # the gain came from the lower exploration noise alone (noise only 26.2% vs noise + centring 23.1% sustained;
        # experiments/2026-11-02_gearbase_precision_finetune.txt)


# local assets (source/shelf_retrieval/shelf_retrieval/assets), generated from the Factory USDs by scripts/make_*.py
_ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "assets")
# Factory base with the medium/small axles flattened (scripts/make_gear_base_single_axle.py --keep large)
LARGE_ONLY_GEAR_BASE_USD = os.path.join(_ASSETS, "factory_gear_base_large_only.usd")
# Factory large gear with its origin moved onto its axis in xy (scripts/make_gear_centered.py --gear large)
LARGE_GEAR_CENTERED_USD = os.path.join(_ASSETS, "factory_gear_large_centered.usd")


@configclass
class UR5ShelfRetrievalPregraspGearBaseLargeEnvCfg(UR5ShelfRetrievalPregraspGearBaseEnvCfg):
    """GearBase with the LARGE gear (62 mm) instead of the medium one (42 mm); everything else as GearBase.

    - Base without the medium/small axles: with all three axles the open finger lands on the empty medium axle and a
      centred vertical grasp fails (16/44 vs 44/44 without it; experiments/2026-11-03_gearbase_large_assets.txt).
    - Base moved back 5.05 cm (x 0.73 -> 0.7805) so the large gear centre is where the medium one was (0.7502, 0),
      under the unchanged pre-grasp hand.
    - Gear origin on the gear axis (centred copy of the asset). The Factory origin is 30.25 mm off the axis, on the rim;
      rewards and observations use the origin, and a policy aiming at it pinched the rim (0% sustained, run
      2026-11-03_16-43-01_gearbase_large_ft3625). The official examples correct this offset in code; here it is baked
      into the asset so the reward/observation code stays the same as for the medium gear.
    - Gear mass 26 g (medium 12 g scaled by volume).
    - Grasp check finger lower bound lowered (large gear held at finger ~0.266 rad; medium ~0.52).
    """

    # held large gear: finger 0.261-0.266 rad in scripted grasps; 0.25 leaves ~0.01 margin (0.27 passed 0%).
    # read by mdp.rewards._gear_grasp_now (default 0.30 when an env cfg does not set it)
    grasp_finger_lo: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        self.scene.gear_base.spawn.usd_path = os.path.abspath(LARGE_ONLY_GEAR_BASE_USD)
        self.scene.gear_base.init_state.pos = (0.7805, 0.0, 0.20)
        self.scene.object.spawn.usd_path = os.path.abspath(LARGE_GEAR_CENTERED_USD)
        self.scene.object.spawn.mass_props.mass = 0.026
        # on the large axle: base x 0.7805 + large axle offset -0.03025
        self.scene.object.init_state = RigidObjectCfg.InitialStateCfg(pos=[0.75025, 0.0, 0.2025], rot=[1, 0, 0, 0])


# Factory medium gear with its origin moved onto its axis in xy (scripts/make_gear_centered.py --gear medium)
MEDIUM_GEAR_CENTERED_USD = os.path.join(_ASSETS, "factory_gear_medium_centered.usd")


@configclass
class UR5ShelfRetrievalPregraspGearBaseCenteredEnvCfg(UR5ShelfRetrievalPregraspGearBaseEnvCfg):
    """GearBase (medium gear) with ONLY the gear origin moved onto the gear axis; everything else unchanged.

    Control for the large-gear result: the Factory medium origin is 20.25 mm off the axis (rewards and observations
    use the origin). Same base (all three axles, x 0.73), mass 12 g, grasp check finger 0.30-0.70.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.object.spawn.usd_path = os.path.abspath(MEDIUM_GEAR_CENTERED_USD)
        # on the medium axle: base x 0.73 + medium axle offset +0.02025
        self.scene.object.init_state = RigidObjectCfg.InitialStateCfg(pos=[0.75025, 0.0, 0.2025], rot=[1, 0, 0, 0])


# Factory base with the large/small axles flattened (scripts/make_gear_base_single_axle.py --keep medium)
MEDIUM_ONLY_GEAR_BASE_USD = os.path.join(_ASSETS, "factory_gear_base_medium_only.usd")


@configclass
class UR5ShelfRetrievalPregraspGearBaseCenteredMediumOnlyEnvCfg(UR5ShelfRetrievalPregraspGearBaseCenteredEnvCfg):
    """Centred medium gear on a base with ONLY the medium axle (large/small axles flattened); otherwise unchanged.

    Scripted grasp: 44/44 lifted vs 34/44 on the 3-axle base, where a finger rests on a neighbouring empty axle and
    the hand stops ~2 cm high (experiments/2026-11-03_gearbase_large_assets.txt).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.gear_base.spawn.usd_path = os.path.abspath(MEDIUM_ONLY_GEAR_BASE_USD)


@configclass
class UR5ShelfRetrievalPregraspGearBaseCenteredMediumOnlyLargeMatchEnvCfg(
    UR5ShelfRetrievalPregraspGearBaseCenteredMediumOnlyEnvCfg
):
    """Medium gear in the large-gear env's conditions: centred origin, single-axle base, mass 26 g, grasp check finger
    lower bound 0.25. The only remaining difference from the large env is the gear itself (42 vs 62 mm).
    """

    grasp_finger_lo: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        self.scene.object.spawn.mass_props.mass = 0.026


# ======================= place task (gear from the shelf floor onto a peg on a second shelf) =======================
# Second shelf = copy of the tier-1 shelf turned 90 deg about the robot base z axis: it stands on the +y side with its
# opening toward the robot (-y). Same distance from the base as shelf 1 (centre 0.76 m), so the same reach applies:
# a vertical approach at insertion height (TCP z 0.25-0.30) is safe up to ~0.76-0.79 m horizontal distance; a shelf
# placed side by side at the same x would put its cavity ~1.2 m away (out of reach).
PLACE_PEG_POS = (0.0, 0.70, 0.20)  # peg (= medium axle) axis on the shelf-2 floor top (z 0.20)
_YAW90 = (0.7071068, 0.0, 0.0, 0.7071068)


def _shelf2_box(name, size, pos):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Shelf2B_" + name,
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1000.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


# shelf-1 parts (size, pos) with (x, y) -> (-y, x) and sizes swapped in x/y; side walls cover tier 1 only (z 0.20-0.87)
_SHELF2_PARTS = {}
for _n, _size, _pos in [
    ("floor", (0.83, 0.42, 0.08), (0.0, 0.76, 0.16)),        # top face z 0.20
    ("ceiling", (0.83, 0.42, 0.02), (0.0, 0.76, 0.86)),      # z 0.85-0.87
    ("wall_xneg", (0.08, 0.42, 0.67), (-0.445, 0.76, 0.535)),  # inner face x -0.405
    ("wall_xpos", (0.08, 0.42, 0.67), (0.445, 0.76, 0.535)),   # inner face x +0.405
    ("back_wall", (0.83, 0.08, 0.65), (0.0, 0.99, 0.525)),     # inner face y 0.95
]:
    _SHELF2_PARTS[_n] = _shelf2_box(_n, _size, _pos)


@configclass
class UR5ShelfRetrievalPlaceEnvCfg(UR5ShelfRetrievalPregraspV2EnvCfg):
    """Place task scene: gear on the shelf-1 floor (as the floor task, centred-origin gear) + second shelf with a peg.

    Peg = the medium axle of the single-axle Factory gear base (9.5 mm axle, 20 mm high, for the 10 mm gear hole),
    base turned 90 deg so the axle sits at PLACE_PEG_POS. Reward: experiments/2026-11-04_place_reward_draft.txt
    (v2.1 grasp terms, lifting terms off near the peg, carry / align / insert terms, sustained "inserted").
    Observations unchanged in size: the object_pose command is fixed at PLACE_PRE (robot base = env origin), so
    floor-grasp checkpoints load. Terminations unchanged.
    """

    def __post_init__(self):
        super().__post_init__()
        # gear origin on the gear axis (same centred asset as the GearBase-Centered envs); spawn pose and
        # randomization unchanged, so the gear centre is now at the spawn point (0.75, 0) instead of 2 cm behind it
        self.scene.object.spawn.usd_path = os.path.abspath(MEDIUM_GEAR_CENTERED_USD)
        for n, part in _SHELF2_PARTS.items():
            setattr(self.scene, f"shelf2b_{n}", part)
        # medium axle is +20.25 mm along the base x axis; base x -> world +y after the 90 deg turn
        self.scene.peg = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Peg",
            spawn=sim_utils.UsdFileCfg(
                usd_path=os.path.abspath(MEDIUM_ONLY_GEAR_BASE_USD),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(PLACE_PEG_POS[0], PLACE_PEG_POS[1] - 0.02025, PLACE_PEG_POS[2]), rot=_YAW90
            ),
        )
        self.episode_length_s = 12.0
        # fixed command = pre-insert point (robot frame; the base sits at the env origin with identity rotation)
        r = self.commands.object_pose.ranges
        r.pos_x, r.pos_y, r.pos_z = (PLACE_PRE[0],) * 2, (PLACE_PRE[1],) * 2, (PLACE_PRE[2],) * 2
        self.commands.object_pose.resampling_time_range = (1.0e6, 1.0e6)
        self.commands.object_pose.debug_vis = False
        _apply_place_reward(self)
        # shoulder pan target limited to +-120 deg around the reset pose (-0.146 rad), like the finger clip: the policy
        # can no longer carry the gear round behind the robot (smokes 5-10, 11-07: up to 54% of exiting gears went
        # there and were swung down or flung out of the hand). The peg side needs ~+90 deg.
        # smoke 11 (11-08): with only the pan limited, the arm still tipped back over the top (shoulder_lift past
        # -90 deg, median -118) to carry the gear behind the base -> shoulder_lift target limited to >= -95 deg
        self.actions.arm_action.clip = {
            "shoulder_pan_joint": (PLACE_PAN_RESET - PLACE_PAN_RANGE, PLACE_PAN_RESET + PLACE_PAN_RANGE),
            "shoulder_lift_joint": (PLACE_LIFT_MIN, 1.0e6),
        }


PLACE_PEG_XY = PLACE_PEG_POS[:2]
PLACE_Z_SEAT = 0.200  # gear root height seated on the peg (measured 0.2001)
PLACE_PRE = (PLACE_PEG_POS[0], PLACE_PEG_POS[1], 0.245)  # gear bottom 2 cm above the axle top
PLACE_GATE_RADIUS = 0.03  # lifting terms off within this xy distance of the peg
PLACE_X_OUT = 0.50  # gear x below this = out of the shelf-1 cavity (opening at x 0.55)
PLACE_PAN_RESET = -0.146  # shoulder_pan_joint at reset (pregrasp pose)
PLACE_PAN_RANGE = math.radians(120.0)  # allowed pan target range around the reset pose
PLACE_LIFT_MIN = math.radians(-95.0)  # shoulder_lift target lower bound (-90 = upper arm vertical; reset -51 deg)
PLACE_EXIT_WP = (0.50, 0.0, 0.40)  # shelf-1 opening (on the x_switch plane), centred in y: carry_coarse pull point
# while the gear is in shelf 1 (was (0.40, 0, 0.40) for the route version, smoke 8 / carry-only 11-07)


def _apply_place_reward(cfg):
    finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
    peg = {"peg_xy": PLACE_PEG_XY}
    # replaced by the carry terms
    cfg.rewards.object_goal_tracking = None
    cfg.rewards.object_goal_tracking_fine_grained = None
    # reaching_object (w 1) and grasp_hold (w 3) as reward v2.1.
    # lifting terms: off near the peg (lowering onto it) and inside shelf 1 (x >= PLACE_X_OUT): main run 11-05 held the
    # gear up in shelf 1 for lifting_object instead of leaving
    cfg.rewards.lifting_object = RewTerm(
        func=mdp.place_lifted_and_grasped,
        weight=15.0,
        params={"minimal_height": 0.245, "finger_cfg": finger, "gate_radius": PLACE_GATE_RADIUS, "x_off": PLACE_X_OUT,
                "max_azimuth": math.radians(120.0), **peg},
    )  # max_azimuth: smoke 5 (11-07) still dropped gears behind the robot, where lifting kept paying
    cfg.rewards.grasp_lift_progress = RewTerm(
        func=mdp.place_grasp_lift_progress,
        weight=5.0,
        params={"rest_height": 0.195, "max_rise": 0.05, "finger_cfg": finger, "gate_radius": PLACE_GATE_RADIUS,
                "x_off": PLACE_X_OUT, **peg},
    )  # no azimuth cut here: with it (smoke 6, 11-07) the gear stopped leaving shelf 1
    cfg.rewards.carry_coarse = RewTerm(
        func=mdp.place_carry_staged,
        weight=16.0,
        # inside shelf 1, pull toward the opening instead of diagonally at the peg: smoke 5/7 (11-07) gears struck
        # the front corner of the shelf-1 +y wall. Route version (smoke 8 / carry-only) cut corner strikes but also
        # exits; now a narrow curve (inner_std 0.3) toward the opening, matched to the outer value there
        params={"target": PLACE_PRE, "waypoint": PLACE_EXIT_WP, "x_switch": PLACE_X_OUT, "std": 0.8,
                "inner_std": 0.3, "finger_cfg": finger},
    # (ramp + azimuth cut on this term tried in smoke 10, 11-07: no gain, reverted)
    )  # std 0.3 -> 0.8: 0.3 gave ~0 signal at the 0.8-1.0 m start distance (smoke test 11-05)
    cfg.rewards.carry_fine = RewTerm(
        func=mdp.place_carry, weight=5.0, params={"target": PLACE_PRE, "std": 0.05, "finger_cfg": finger}
    )
    cfg.rewards.peg_align = RewTerm(
        func=mdp.place_peg_align,
        weight=5.0,
        params={"std": 0.005, "max_xy": 0.03, "max_z": 0.27, "finger_cfg": finger, **peg},
    )
    cfg.rewards.insert_depth = RewTerm(
        func=mdp.place_insert_depth,
        weight=10.0,
        params={"max_xy": 0.004, "z_top": PLACE_PRE[2], "z_seat": PLACE_Z_SEAT, "finger_cfg": finger, **peg},
    )
    cfg.rewards.inserted = RewTerm(
        func=mdp.place_inserted, weight=30.0, params={"max_xy": 0.002, "max_z": 0.210, "max_tilt_deg": 10.0, **peg}
    )
    # waypoints for the route out of shelf 1 and around to shelf 2 (smoke test 11-05: held gears got stuck pushed
    # against the shelf-1 +y side wall); azimuth target = direction of the peg (pi/2); weight 5 -> 10 with the shelf-1
    # lifting gate
    cfg.rewards.waypoint_exit = RewTerm(
        func=mdp.place_waypoint_exit,
        weight=10.0,
        # pays only with the gear lifted: main run 11-05 dropped most gears in shelf 1 after pushing them out low
        # and not behind the robot (|azimuth| > 120 deg): smoke 11-05 exitz dropped 49% there after overshooting the peg
        params={
            "x_in": 0.80,
            "x_out": PLACE_X_OUT,
            "finger_cfg": finger,
            "min_height": 0.245,
            "max_azimuth": math.radians(120.0),
        },
    )  # (centre gate on this term, exit band x 0.40-0.55 |y| < 0.30, tried in smoke 14 11-08: no centre exits, removed)
    # no drop penalty: tried -20 per drop (smoke 8 / ablation 11-07); it shrank exits and added little on top of the
    # carry change
    # (centre_in_shelf, weight 3, tried in smoke 11 11-08: no effect on the gear's y in shelf 1, removed)
    # (wall_proximity cost, -5 near the opening, tried in smoke 13 11-08: exit path unchanged, removed)
    cfg.rewards.waypoint_turn = RewTerm(
        func=mdp.place_waypoint_turn,
        weight=10.0,
        # x_out 0.45 (not PLACE_X_OUT): turn only once the gear is fully out of shelf 1; smoke 5 (11-07) turning
        # drops came from the gear striking the front corner of the shelf-1 +y wall (x ~0.55)
        params={"x_out": 0.45, "target_azimuth": math.pi / 2, "finger_cfg": finger},
    )
    # gripper below the shelf-floor top (z 0.20): main run 11-08 blow-ups came from the gripper driven under the
    # shelf-2 floor / to the ground in front of it (EE z 0.00-0.08) after a gear released on the shelf-2 floor;
    # normal grasps keep EE z >= 0.213 (rollouts of model_3900/3924). Full cost 5 cm below: -0.6 per step.
    cfg.rewards.ee_below_floor = RewTerm(
        func=mdp.place_ee_below_floor, weight=-30.0, params={"z_min": 0.20, "ramp": 0.05}
    )
