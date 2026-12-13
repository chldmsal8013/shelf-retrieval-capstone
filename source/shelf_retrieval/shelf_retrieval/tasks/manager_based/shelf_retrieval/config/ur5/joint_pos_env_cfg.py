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
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402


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
# 11-10 (professor feedback: higher place shelf): shelf 2 raised 10 cm (floor top 0.20 -> 0.30) and the peg moved
# closer (y 0.70 -> 0.62) so a vertical (top-down) insertion stays reachable: offline IK, peg y 0.62 floor 0.30:
# seated / pre-insert / 15 cm above all collision-free with |sin q3|, |sin q5| >= 0.5 (at y 0.70 the point 15 cm
# above the peg has no vertical IK) -- experiments/2026-11-04_place_reward_draft.txt section 32-33
PLACE_SHELF2_DZ = float(os.environ.get("SHELF_PLACE_SHELF2_DZ", "0.10"))  # 11-16 (section 60): env override for the original-height check
# 11-13 (sections 46-48): peg = medium-only base with the axle replaced by a thinner one (r 3.25 vs 4.75 mm, gear
# hole r 5.0), a 5 mm conical lead-in to r 1.5 mm, and 2 cm taller (top 0.345 vs 0.325; scripts/make_gear_base_chamfer_
# peg.py). The Factory fit (0.25 mm clearance) took a free gear only at 0 mm offset; on the original height the fingertips
# hit the base plate before a held gear reached the axle. Scripted: release ~8 mm on the axle -> 61/63 seated
PLACE_PEG_USD = os.path.join(_ASSETS, "factory_gear_base_medium_chamfer.usd")
PLACE_PEG_POS = (0.0, float(os.environ.get("SHELF_PLACE_PEG_Y", "0.62")), 0.20 + PLACE_SHELF2_DZ)  # peg (= medium axle) axis on the shelf-2 floor top (z 0.30)
_YAW90 = (0.7071068, 0.0, 0.0, 0.7071068)
_YAWM90 = (0.7071068, 0.0, 0.0, -0.7071068)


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
    ("floor", (0.83, 0.42, 0.08), (0.0, 0.76, 0.16)),        # top face z 0.20 (+ PLACE_SHELF2_DZ)
    ("ceiling", (0.83, 0.42, 0.02), (0.0, 0.76, 0.86)),      # z 0.85-0.87 (+ PLACE_SHELF2_DZ)
    ("wall_xneg", (0.08, 0.42, 0.67), (-0.445, 0.76, 0.535)),  # inner face x -0.405
    ("wall_xpos", (0.08, 0.42, 0.67), (0.445, 0.76, 0.535)),   # inner face x +0.405
    ("back_wall", (0.83, 0.08, 0.65), (0.0, 0.99, 0.525)),     # inner face y 0.95
]:
    _SHELF2_PARTS[_n] = _shelf2_box(_n, _size, (_pos[0], _pos[1], _pos[2] + PLACE_SHELF2_DZ))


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
        # medium axle is +20.25 mm along the base x axis; base turned -90 deg (base x -> world -y) so the 150 x 75 mm
        # plate (y 0.565-0.715) stays on the shelf-2 floor (front edge y 0.55) with the axle at y 0.62
        self.scene.peg = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Peg",
            spawn=sim_utils.UsdFileCfg(
                usd_path=os.path.abspath(PLACE_PEG_USD),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(PLACE_PEG_POS[0], PLACE_PEG_POS[1] + 0.02025, PLACE_PEG_POS[2]), rot=_YAWM90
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
PLACE_Z_SEAT = 0.200 + PLACE_SHELF2_DZ  # gear root height seated on the peg (measured 0.2001 at floor 0.20)
PLACE_AXLE_TOP = PLACE_Z_SEAT + 0.045  # axle tip height (the gear bottom is 5 mm above the gear root)
PLACE_PRE = (PLACE_PEG_POS[0], PLACE_PEG_POS[1], PLACE_Z_SEAT + 0.065)  # gear bottom 2.5 cm above the axle top (11-13: +2 cm with the taller axle)
PLACE_GATE_RADIUS = 0.03  # lifting terms off within this xy distance of the peg (hard cut, before 11-10)
# 11-10 soft handoff: lifting terms fade linearly from 1 at PLACE_HANDOFF[1] to 0 at PLACE_HANDOFF[0] (xy from the
# peg) while descend_soft fades in over the same band; gated smoke (section 35) stalled 3-5 cm short of the hard cut
PLACE_HANDOFF = (0.02, 0.08)
PLACE_X_OUT = 0.50  # gear x below this = out of the shelf-1 cavity (opening at x 0.55)
PLACE_PAN_RESET = -0.146  # shoulder_pan_joint at reset (pregrasp pose)
PLACE_PAN_RANGE = math.radians(120.0)  # allowed pan target range around the reset pose
PLACE_LIFT_MIN = math.radians(-95.0)  # shoulder_lift target lower bound (-90 = upper arm vertical; reset -51 deg)
# 11-11: waypoint_exit / waypoint_turn fade linearly from 1 at gear y 0.45 to 0 at the shelf-2 opening (y 0.55), so
# holding the gear in shelf 2 no longer earns ~20 per step whatever its distance to the peg (notes section 42)
PLACE_WP_FADE_Y = (0.45, 0.55)
PLACE_EXIT_WP = (0.50, 0.0, 0.40)  # shelf-1 opening (on the x_switch plane), centred in y: carry_coarse pull point
# while the gear is in shelf 1 (was (0.40, 0, 0.40) for the route version, smoke 8 / carry-only 11-07)


def _apply_place_reward(cfg):
    finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
    peg = {"peg_xy": PLACE_PEG_XY}
    # replaced by the carry terms
    cfg.rewards.object_goal_tracking = None
    cfg.rewards.object_goal_tracking_fine_grained = None
    # reaching_object (w 1) and grasp_hold (w 3) as reward v2.1.
    # 11-12 (section 44): grasp_hold only inside shelf 1 (gear x >= PLACE_X_OUT); out of it, holding paid 3 per step
    # anywhere and trained policies parked the gear ~0.44 m from P_pre (sections 41-43)
    cfg.rewards.grasp_hold = RewTerm(
        func=mdp.object_grasped_in_shelf1, weight=3.0, params={"x_min": PLACE_X_OUT, "finger_cfg": finger}
    )
    # lifting terms: off near the peg (lowering onto it) and inside shelf 1 (x >= PLACE_X_OUT): main run 11-05 held the
    # gear up in shelf 1 for lifting_object instead of leaving
    # 11-13 (section 46): lifting_object hard 0 within PLACE_HANDOFF[1] (8 cm, xy) of the peg; before, it faded
    # 0 -> 1 over 2 -> 8 cm, and the low-start smoke (section 45) drifted up and away while still being paid lifting
    # 11-13 (section 50): both lifting terms now gated like grasp_hold: paid only inside shelf 1 (gear x >= PLACE_X_OUT),
    # 0 everywhere out of it; replaces the 8 cm peg cut and the x_off (0 inside shelf 1) cut. Section 49: fresh
    # low-start policies parked the gear 11-41 cm from the peg (outside the 8 cm cut) and collected lifting there
    cfg.rewards.lifting_object = RewTerm(
        func=mdp.place_lifted_and_grasped,
        weight=15.0,
        params={"minimal_height": 0.245, "finger_cfg": finger, "gate_radius": None, "x_min": PLACE_X_OUT,
                "max_azimuth": math.radians(120.0), **peg},
    )  # max_azimuth: smoke 5 (11-07) still dropped gears behind the robot, where lifting kept paying
    cfg.rewards.grasp_lift_progress = RewTerm(
        func=mdp.place_grasp_lift_progress,
        weight=5.0,
        params={"rest_height": 0.195, "max_rise": 0.05, "finger_cfg": finger, "gate_radius": None,
                "x_min": PLACE_X_OUT, **peg},
    )  # no azimuth cut here: with it (smoke 6, 11-07) the gear stopped leaving shelf 1
    cfg.rewards.carry_coarse = RewTerm(
        func=mdp.place_carry_staged,
        weight=16.0,
        # inside shelf 1, pull toward the opening instead of diagonally at the peg: smoke 5/7 (11-07) gears struck
        # the front corner of the shelf-1 +y wall. Route version (smoke 8 / carry-only) cut corner strikes but also
        # exits; now a narrow curve (inner_std 0.3) toward the opening, matched to the outer value there
        # outer_offset -0.5 (11-11, section 41): trained policies held the gear longer but farther from P_pre
        # (carry per episode up, per step down, section 40); holding outside shelf 1 now costs 8 per step unless the
        # gear is close (net 0 at value 0.5, |gear - P_pre| ~0.44 m). Not inside shelf 1 (value there <= 0.24).
        params={"target": PLACE_PRE, "waypoint": PLACE_EXIT_WP, "x_switch": PLACE_X_OUT, "std": 0.8,
                "inner_std": 0.3, "finger_cfg": finger, "outer_offset": -0.5},
    # (ramp + azimuth cut on this term tried in smoke 10, 11-07: no gain, reverted)
    )  # std 0.3 -> 0.8: 0.3 gave ~0 signal at the 0.8-1.0 m start distance (smoke test 11-05)
    cfg.rewards.carry_fine = RewTerm(
        func=mdp.place_carry, weight=5.0, params={"target": PLACE_PRE, "std": 0.05, "finger_cfg": finger}
    )
    cfg.rewards.peg_align = RewTerm(
        func=mdp.place_peg_align,
        weight=5.0,
        params={"std": 0.005, "max_xy": 0.03, "max_z": PLACE_PRE[2] + 0.025, "finger_cfg": finger, **peg},
    )
    cfg.rewards.insert_depth = RewTerm(
        func=mdp.place_insert_depth,
        weight=10.0,
        params={"max_xy": 0.004, "z_top": PLACE_PRE[2], "z_seat": PLACE_Z_SEAT, "finger_cfg": finger, **peg},
    )
    # 11-13 (section 48): release on the axle. A held gear cannot be pushed down to the seat (fingertips reach the base
    # plate at gear root z ~0.324); scripted release with the gear ~8 mm on the axle (root z 0.333) seated 61/63. Pays the
    # commanded finger opening while the gear root is 5-14 mm onto the axle (z 0.326-0.340) within 4 mm of its axis.
    # Weight below insert_depth / inserted.
    cfg.rewards.release_on_axle = RewTerm(
        func=mdp.place_release_open,
        weight=5.0,
        params={"max_xy": 0.004, "z_min": PLACE_Z_SEAT + 0.026, "z_max": PLACE_AXLE_TOP - 0.005, **peg},
    )
    cfg.rewards.inserted = RewTerm(
        func=mdp.place_inserted, weight=30.0, params={"max_xy": 0.002, "max_z": PLACE_Z_SEAT + 0.010, "max_tilt_deg": 10.0, **peg}
    )
    # waypoints for the route out of shelf 1 and around to shelf 2 (smoke test 11-05: held gears got stuck pushed
    # against the shelf-1 +y side wall); azimuth target = direction of the peg (pi/2); weight 5 -> 10 with the shelf-1
    # lifting gate
    # 11-12 (section 43): both waypoints paid as progress, value(now) - value(last step) (mdp.place_progress), not the
    # value itself: per step the value paid ~20 for just holding past the turn (sections 41-42); the y fade
    # (PLACE_WP_FADE_Y) is off with progress pay, since fading would make entering shelf 2 cost
    cfg.rewards.waypoint_exit = RewTerm(
        func=mdp.place_progress,
        weight=10.0,
        # pays only with the gear lifted: main run 11-05 dropped most gears in shelf 1 after pushing them out low
        # and not behind the robot (|azimuth| > 120 deg): smoke 11-05 exitz dropped 49% there after overshooting the peg
        params={"value_fn": "place_waypoint_exit", "value_params": {
            "x_in": 0.80,
            "x_out": PLACE_X_OUT,
            "finger_cfg": finger,
            "min_height": 0.245,
            "max_azimuth": math.radians(120.0),
        }},
    )  # (centre gate on this term, exit band x 0.40-0.55 |y| < 0.30, tried in smoke 14 11-08: no centre exits, removed)
    # no drop penalty: tried -20 per drop (smoke 8 / ablation 11-07); it shrank exits and added little on top of the
    # carry change
    # (centre_in_shelf, weight 3, tried in smoke 11 11-08: no effect on the gear's y in shelf 1, removed)
    # (wall_proximity cost, -5 near the opening, tried in smoke 13 11-08: exit path unchanged, removed)
    cfg.rewards.waypoint_turn = RewTerm(
        func=mdp.place_progress,
        weight=10.0,
        # x_out 0.45 (not PLACE_X_OUT): turn only once the gear is fully out of shelf 1; smoke 5 (11-07) turning
        # drops came from the gear striking the front corner of the shelf-1 +y wall (x ~0.55)
        params={"value_fn": "place_waypoint_turn", "value_params": {
            "x_out": 0.45, "target_azimuth": math.pi / 2, "finger_cfg": finger}},
    )
    # gripper below the shelf-floor top (z 0.20): main run 11-08 blow-ups came from the gripper driven under the
    # shelf-2 floor / to the ground in front of it (EE z 0.00-0.08) after a gear released on the shelf-2 floor;
    # normal grasps keep EE z >= 0.213 (rollouts of model_3900/3924). Full cost 5 cm below: -0.6 per step.
    cfg.rewards.ee_below_floor = RewTerm(
        func=mdp.place_ee_below_floor, weight=-30.0, params={"z_min": 0.20, "ramp": 0.05}
    )
    # (ee_ceiling_edge / ee_floor_edge, -30 within 6 cm of the shelf-2 front edges, tried in the edge smoke 11-09:
    # ceiling blow-ups remained (gear pushed up under the slab, 1-3 cm behind the edge), removed)
    # straight-down pull over the peg: model_3924 holds the gear within 3 cm (xy) of the peg but at z 0.60-0.65,
    # ~0.4 m above PLACE_PRE, where carry_fine (std 0.05) is flat and carry_coarse (std 0.8) is weak
    # vertical pre-insert pose: model_3924 hovered over the peg with the gripper ~60 deg from vertical (top-down IK
    # is not reachable at that height), so insertion needed a large reorientation; pay for a top-down gripper while
    # the held gear is within 10 cm (xy) of the peg (60 deg -> 0.33, vertical -> 1)
    # (upright_near_peg, w 10, sections 33-36: removed 11-10 with the staged descent; it paid for a vertical gripper
    # at any height, but at the hover height (EE z ~0.83) a vertical gripper has no IK at all (section 37))
    # (descend with a hard 30 deg tilt gate, gated smoke 11-10 section 35: gate never opened, removed)
    # (soft descent, place_descend_soft w 30, section 36: tilt still 83 deg; vertical is not reachable at the hover)
    # staged descent (11-10): stage 1 pays lowering only (no tilt factor), stage 2 (gear z <= 0.46, EE ~0.47: the
    # highest stable vertical IK at the peg, section 37) adds a vertical-gripper term. base 20 = lifting 15 +
    # progress 5 (faded over the same 8 -> 2 cm band); lowering 0.95 -> 0.345 adds up to 15 (hover 0.82: 3.2,
    # z 0.46: 12.1), vertical below 0.46 up to 10 (upright = 1 - tanh(tilt / 60 deg): 80 deg 0.13, 0 deg 1).
    cfg.rewards.descend = RewTerm(
        func=mdp.place_descend_staged,
        weight=1.0,
        params={
            "r_in": PLACE_HANDOFF[0], "r_out": PLACE_HANDOFF[1], "z_high": 0.95, "z_mid": 0.46, "z_low": PLACE_PRE[2],
            "tilt_std": math.radians(60.0), "base": 20.0, "w_low": 15.0, "w_up": 10.0, "finger_cfg": finger, **peg,
        },
    )


PLACE_LOWSTART_POSES = os.environ.get("SHELF_PLACE_LOWSTART_POSES", os.path.join(_ASSETS, "place_lowstart_poses.json"))
PLACE_LOWSTART_BAND_POSES = os.path.join(_ASSETS, "place_lowstart_band_poses.json")  # section 72


@configclass
class UR5ShelfRetrievalPlaceLowStartEnvCfg(UR5ShelfRetrievalPlaceEnvCfg):
    """Diagnostic (11-12, notes section 45): episodes start with the gear already in the hand above the peg, low
    (gear z 0.46-0.55, xy within 2 cm of the peg), gear flat and centred between the fingers, gripper tilted by the
    smallest stable angle (0 deg at z 0.46). Poses: offline IK (scratchpad ik_lowstart.py). Rewards as Place."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_held_low = EventTerm(
            func=mdp.reset_held_at_pose, mode="reset",
            params={"poses_file": os.path.abspath(PLACE_LOWSTART_POSES), "finger_pos": 0.451},
        )
        # 11-13 (section 51): no holding reward anywhere in LowStart. Gated out near the peg the policy held the gear
        # up 11-41 cm away (section 49); gated to shelf 1 only, it carried the gear back into shelf 1 (section 50)
        self.rewards.lifting_object.weight = 0.0
        self.rewards.grasp_lift_progress.weight = 0.0
        # 11-13 (section 52): with no holding reward at all, 97-100% drops (section 51); a small hold paid anywhere
        # (not shelf-1 gated, which would recreate the section-50 refuge), 1/6 of the Place grasp_hold
        self.rewards.grasp_hold = RewTerm(
            func=mdp.object_grasped, weight=0.5,
            params={"finger_cfg": SceneEntityCfg("robot", joint_names=["finger_joint"])},
        )
        # 11-15 (section 53): section 52 still dropped ~100%: away from P_pre, carry_coarse (outer_offset -0.5) cost up
        # to ~-5/step held vs +0.5 grasp_hold, and a drop cost nothing. Offset 0 (holding never a net loss) and a
        # one-off drop penalty: weight -1000 x dt 0.02 = -20 per drop, ~30 steps of holding at the start pose
        self.rewards.carry_coarse.params["outer_offset"] = 0.0
        # 11-15 (section 54): arm_action is relative to the default joint pose, whose EE is in shelf 1 (0.75, 0, 0.30),
        # so action 0 pulled every LowStart gear back into shelf 1 (section 53). Default pose = the central low-start
        # pose (place_lowstart_poses.json #9, gear (0, 0.62, 0.50), tilt 10 deg): action 0 = stay above the peg.
        # The other 20 start poses are within 0.03-0.07 rad of it. LowStart policies do not transfer to Place.
        self.scene.robot.init_state.joint_pos.update({
            "shoulder_pan_joint": 1.432, "shoulder_lift_joint": -0.651, "elbow_joint": -0.525,
            "wrist_1_joint": -0.535, "wrist_2_joint": -1.676, "wrist_3_joint": 5.742,
        })
        if os.environ.get("SHELF_PLACE_LOWSTART_DEFAULT_Q"):  # section 60: default pose for another peg location
            _q = [float(v) for v in os.environ["SHELF_PLACE_LOWSTART_DEFAULT_Q"].split(",")]
            self.scene.robot.init_state.joint_pos.update(dict(zip(
                ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"], _q)))
        # 11-16 (section 56): descend base 20 was paid for any held gear within r_in, so model_298 hovered at z ~0.55
        # tilted ~115 deg (section 55). Base now x low (0 at z 0.95 -> 1 at P_pre) x (1 - tanh(tilt / 60 deg)):
        # hover z 0.55 / 115 deg pays ~0.6 instead of 20; P_pre height, vertical pays 20
        self.rewards.descend.params["base_shaped"] = True
        self.rewards.drop_penalty = RewTerm(
            func=mdp.is_terminated_term, weight=-1000.0, params={"term_keys": "object_dropping"}
        )
        # 11-17 (section 63): holding on over the axle paid ~71/step vs 30/step seated after a release, so not
        # releasing was optimal. Seated now pays 100 (> any hover), and the held-only terms pay x0.25 while the gear is
        # held in the release band (within 4 mm of the axis, root z 5-14 mm onto the axle): ~18/step there.
        self.rewards.inserted.weight = 100.0
        _rel = self.rewards.release_on_axle.params
        # 11-19 (section 70): + grace 15 steps. With the instant x0.25 the centred gear hovered 1.5 cm above the band
        # (section 69: ~85/step there vs ~25 in the band); now the first 15 consecutive steps in the band pay in full.
        # 11-21 (section 74): zone top 0.340 -> 0.36 and x0.25 -> x0. With the latch (sections 72-73) the centred gear
        # hovered at z ~0.348, just above the band top, where held shaping still paid in full.
        _zone = (*_rel["peg_xy"], _rel["max_xy"], _rel["z_min"], 0.36, 0.0, 15)
        # 11-21 (section 75): the gear then hovered at z 0.367, just above the zone. Now one-way: once the gear has spent
        # 15 steps in total (cumulative, not consecutive) within 4 mm of the axis at z <= 0.36, held shaping is 0 for the
        # rest of the episode wherever the gear goes.
        _zone = (*_rel["peg_xy"], _rel["max_xy"], 0.0, 0.36, 0.0, 15, True)
        for _name in ("descend", "carry_coarse", "carry_fine", "peg_align", "insert_depth"):
            getattr(self.rewards, _name).params["zone_scale"] = _zone
        # 11-21 (section 76): the gear still hovered just outside each zone edge (z 0.348 / 0.366 / 0.367 / 0.370 in
        # sections 72-75), since these terms pay a fixed amount every held step. Now progress form instead, gamma 0.99 =
        # PPO gamma: gamma * phi_t - phi_(t-1), so holding still earns <= 0 anywhere and only the seat pays for finishing.
        # Zone scale off (it would only add a one-step dip).
        for _name in ("descend", "carry_coarse", "carry_fine", "peg_align", "insert_depth"):
            getattr(self.rewards, _name).params["zone_scale"] = None
            getattr(self.rewards, _name).params["progress"] = 0.99
        # 11-22 (section 77): with the held gate every release (seated or not) sent phi to 0, so descending before release
        # gained nothing net and releases came from the hover height (z 0.36-0.38). Now phi from the gear pose alone: a
        # gear released onto / seated on the axle keeps its value, a dropped gear loses it.
        for _name in ("descend", "carry_coarse", "carry_fine", "peg_align", "insert_depth"):
            getattr(self.rewards, _name).params["held_gate"] = False
        # 11-23 (section 80): the policy holds the gripper ~22.5 deg off vertical (section 79; the gear is rigid in it), and a
        # tilted gear does not go onto the axle (the scripted insert turns vertical < 1 deg first). Gear-upright factor
        # (1 - tilt / 30 deg)^2 on the progress terms that pay near the axle (22.5 deg -> 0.06, 2 deg -> 0.87).
        for _name in ("descend", "peg_align", "insert_depth"):
            getattr(self.rewards, _name).params["vertical_zero_deg"] = 30.0
        # 11-23 (section 81): with gamma 0.99 the progress form charged 0.01 * phi per held step (~6 phi per episode), so the
        # policy drove phi to 0 (tilt went to 29.6 deg, just under the 30 deg zero point). gamma 1: pure difference, holding
        # any phi costs 0.
        for _name in ("descend", "carry_coarse", "carry_fine", "peg_align", "insert_depth"):
            getattr(self.rewards, _name).params["progress"] = 1.0
        # 11-23 (section 82): the starting policy (model_398) already holds the gripper at 29.6 deg, where (1 - tilt/30)^2 and
        # its slope are ~0, so there was no pull toward vertical. Zero point 60 deg: 29.6 deg -> 0.26 with a slope, 5 -> 0.84.
        for _name in ("descend", "peg_align", "insert_depth"):
            getattr(self.rewards, _name).params["vertical_zero_deg"] = 60.0
        # 11-17 (section 66): the gear seats only within ~3 mm of the axis (section 65), but the policy sees the gear and
        # the target only as two ~0.6 m positions. Extra observation: gear xy - axle xy, x100 (1 = 1 cm), clipped +-5.
        self.observations.policy.peg_offset = ObsTerm(
            func=mdp.object_peg_xy_offset, params={"peg_xy": tuple(_rel["peg_xy"])}
        )
        # 11-18 (section 69), from sections 67-68:
        # - finer arm control: the policy never held the gear within 3 mm for more than 1 step; the low-start arm only
        #   needs small moves around the default pose above the axle, so 0.5 -> 0.1 rad per unit action
        self.actions.arm_action.scale = 0.1
        # 11-23 (section 83): arm action recentred on an upright pre-insertion pose (median joint pose of the 189 band poses:
        # gear z 0.335 on the axle axis, gripper vertical). From the default pose that pose needed raw ~4.4 / -5.8 / 2.8
        # (shoulder lift / elbow / wrist 1), so the policy got low by tilting instead (section 82). Now raw 0 = upright over
        # the axle. Policies trained before this do not transfer (different action meaning).
        self.actions.arm_action.use_default_offset = False
        self.actions.arm_action.offset = {
            "shoulder_pan_joint": 1.3925, "shoulder_lift_joint": -0.2146, "elbow_joint": -1.103,
            "wrist_1_joint": -0.2597, "wrist_2_joint": -1.567, "wrist_3_joint": 5.7387,
        }
        # - the raw gripper output sat at ~6 (clip at 1, std 0.86), so opening was never sampled: penalise raw beyond
        #   +-1.2 (raw 6: ~-11.5/step, raw 2: ~-0.3/step)
        self.rewards.gripper_raw = RewTerm(
            func=mdp.action_raw_excess, weight=-0.5, params={"action_name": "gripper_action", "threshold": 1.2}
        )
        # - gears were low only when 6-18 mm off the axis: descend pays fully only within 4 mm (was 2 cm), fading to
        #   0 at 2 cm (was 8 cm)
        self.rewards.descend.params["r_in"] = 0.004
        self.rewards.descend.params["r_out"] = 0.02
        # 11-20 (section 72), from section 71 (a seat needs the finger target <= 0.4 for >= 3-4 steps; noise gives
        # single steps): one-way release, the gripper stays open once its target goes below 0.4 (same scale / offset /
        # clip as before); logs where the latch triggered (Latch/in_band, centred_above, away, none) and Latch/seated
        g = self.actions.gripper_action
        self.actions.gripper_action = mdp.LatchedReleaseJointPositionActionCfg(
            asset_name=g.asset_name, joint_names=g.joint_names, scale=g.scale, use_default_offset=g.use_default_offset,
            offset=g.offset, clip=g.clip, latch_below=0.4, open_target=0.0, peg_xy=tuple(_rel["peg_xy"]),
            band_max_xy=_rel["max_xy"], band_z_min=_rel["z_min"], band_z_max=_rel["z_max"],
            seat_z_max=self.rewards.inserted.params["max_z"],
        )
        # 11-23 (section 84): section 83's fresh run latched at step 0 (raw ~0 with std 1 crosses the threshold at
        # once) and learned "drop immediately". Block the latch and keep the gripper closed for the first 30 steps.
        self.actions.gripper_action.latch_grace_steps = 30
        # 11-24 (section 85): with grace 30 the gear was centred (xy p50 2.7 mm) and in band at t18-20, then pushed
        # down while held closed, jammed, tilted to 14 deg and slid to 7.5 mm by t30, where it was released. After the
        # grace, allow the latch only within 4 mm of the axis.
        # 11-24 (section 86): the xy gate brought the hover trap back (the det policy never released). Gate off, grace
        # 30 -> 18 (in section 84 the gear was centred and in band at t18-20, before the jam / slide-off).
        self.actions.gripper_action.latch_max_xy = None
        self.actions.gripper_action.latch_grace_steps = 18
        # 11-24 (section 87): automatic release (user's choice). Grace 18 kept; after it the gripper opens by itself on
        # the first step with the gear within 4 mm of the axis, root z in the band 0.326-0.340 and tilt < 10 deg. The
        # policy's gripper output is ignored. Episode timeout unchanged.
        self.actions.gripper_action.auto_release = True
        self.actions.gripper_action.auto_max_tilt_deg = 10.0
        # ... and 30% of episodes start with the gear centred in the release band (root z 0.331-0.338, xy < 1 mm;
        # poses recorded in sim from the scripted insertion, scratchpad scripted_insert8.py --record_z). Raised scene
        # only: off when another low-start pose set is given by env var.
        if not os.environ.get("SHELF_PLACE_LOWSTART_POSES"):
            self.events.reset_held_low.params["band_poses_file"] = os.path.abspath(PLACE_LOWSTART_BAND_POSES)
            self.events.reset_held_low.params["band_frac"] = float(os.environ.get("SHELF_PLACE_LOWSTART_BAND_FRAC", "0.3"))


# ================= low-start Place with the LARGE gear (11-24, notes section 90): same recipe as the medium =================
# The large gear has the same bore (r 5.0 mm) and thickness (gear bottom 5 mm, top 30 mm above the root) as the medium
# one; only the outer radius differs (31 vs 21 mm). So the same chamfered peg (PLACE_PEG_USD) and the same seat / band /
# P_pre heights apply; on the 150 x 75 mm plate the 31 mm gear clears the edges (54.75 / 37.5 mm from the axle).
PLACE_LOWSTART_LARGE_POSES = os.path.join(_ASSETS, "place_lowstart_large_poses.json")
PLACE_LOWSTART_LARGE_BAND_POSES = os.path.join(_ASSETS, "place_lowstart_large_band_poses.json")
PLACE_LARGE_FINGER = 0.266  # finger joint closed on the large gear (GearBase large scripted grasps: 0.261-0.266)
# Start poses: the 21 medium start poses with the large gear settled in the hand (fingers 0.2645, gear 13 mm along the
# approach axis as for the medium gear; scratchpad large_settle.py, 128/128 held). Band poses: 380 poses from the scripted
# insertion with the large gear (scripted_insert8.py, gear root z 0.332-0.338, xy < 1 mm, tilt < 0.6 deg; that run seated
# 63/63, 62/63 with the auto release).
# recentred arm action offset = median joint pose of the large-gear band poses (as section 83 for the medium gear;
# within 0.002 rad of the medium one)
PLACE_LARGE_ARM_OFFSET = {
    "shoulder_pan_joint": 1.3919, "shoulder_lift_joint": -0.2154, "elbow_joint": -1.1039,
    "wrist_1_joint": -0.2603, "wrist_2_joint": -1.5652, "wrist_3_joint": 5.7379,
}


@configclass
class UR5ShelfRetrievalPlaceLowStartLargeEnvCfg(UR5ShelfRetrievalPlaceLowStartEnvCfg):
    """Low-start Place (section 87 recipe: recentred arm action, latch with grace 18 and auto release) with the large
    gear: centred large gear asset (origin on its axis), mass 26 g, grasp check finger lower bound 0.25, start / band
    poses recorded in sim for the large gear (finger closed at PLACE_LARGE_FINGER). Peg, rewards and heights as the
    medium low-start."""

    grasp_finger_lo: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        self.scene.object.spawn.usd_path = os.path.abspath(LARGE_GEAR_CENTERED_USD)
        self.scene.object.spawn.mass_props.mass = 0.026
        ev = self.events.reset_held_low.params
        ev["finger_pos"] = float(os.environ.get("SHELF_PLACE_LARGE_FINGER", PLACE_LARGE_FINGER))
        if not os.environ.get("SHELF_PLACE_LOWSTART_POSES") and os.path.exists(PLACE_LOWSTART_LARGE_POSES):
            ev["poses_file"] = os.path.abspath(PLACE_LOWSTART_LARGE_POSES)
        if "band_poses_file" in ev:
            if os.path.exists(PLACE_LOWSTART_LARGE_BAND_POSES):
                ev["band_poses_file"] = os.path.abspath(PLACE_LOWSTART_LARGE_BAND_POSES)
            else:  # medium band poses do not hold a large gear: no band starts until the large ones exist
                ev["band_frac"] = 0.0
        if PLACE_LARGE_ARM_OFFSET is not None:
            self.actions.arm_action.offset = dict(PLACE_LARGE_ARM_OFFSET)


@configclass
class UR5ShelfRetrievalPlaceCarryTiltEnvCfg(UR5ShelfRetrievalPlaceEnvCfg):
    """Carry-policy tilt fix (11-25, notes section 92), continued from model_3924. Full Place (Place-V0) is unchanged;
    this variant adds one factor to the near-peg terms (descend, peg_align, insert_depth), chosen by SHELF_CARRY_TILT:
      world:  gear-upright factor (1 - tilt / 60 deg)^2, tilt = gear axis vs world z (low-start sections 80-82);
      inhand: gear-in-grasp factor (1 - a / 60 deg)^2, a = gear axis vs gripper approach axis. In the full-pipeline check
              (section 89/91c) hand-offs with a > 30 deg never seated, and a is uncorrelated with the world tilt."""

    def __post_init__(self):
        super().__post_init__()
        mode = os.environ.get("SHELF_CARRY_TILT", "world")
        if mode != "none":
            key = {"world": "vertical_zero_deg", "inhand": "inhand_zero_deg"}[mode]
            for _name in ("descend", "peg_align", "insert_depth"):
                getattr(self.rewards, _name).params[key] = 60.0
        # 11-25 (section 93): SHELF_CARRY_HOLD=orig restores the hold terms model_3924 was trained with (main12, 11-08):
        # grasp_hold everywhere, both lifting terms paid out of shelf 1 (x_off) and off within 3 cm of the peg. The
        # later shelf-1-only gates (sections 44 / 50, made for low-start) pay ~23 per step for staying in shelf 1, and
        # every continuation from model_3924 stopped carrying within ~100 it (section 92 control).
        if os.environ.get("SHELF_CARRY_HOLD", "current") == "orig":
            self.rewards.grasp_hold.func = mdp.object_grasped
            self.rewards.grasp_hold.params.pop("x_min", None)
            for _name in ("lifting_object", "grasp_lift_progress"):
                prm = getattr(self.rewards, _name).params
                prm.pop("x_min", None)
                prm["gate_radius"] = 0.03
                prm["x_off"] = PLACE_X_OUT


# ================= low-start Place on the 3-axle base (11-26, notes experiments/2026-11-26_large_3axle.md) =================
# Base: assets/factory_gear_base_3axle_chamfer.usd (scripts/make_gear_base_3axle_chamfer.py): Factory plate, all three
# axles replaced by the thin chamfered axle (r 3.25 mm, 5 mm cone to r 1.5 mm, top 45 mm above the base origin, as
# PLACE_PEG_USD), spacing widened 5 mm (large -55.5 / small +35.5 mm from medium, tooth gaps 3.5 mm). Turned 0 deg
# (axle line along world x, large axle on the -x side), base origin (-0.02025, 0.62, 0.30): medium axle at (0, 0.62) =
# PLACE_PEG_XY, large axle at (-0.0555, 0.62), small axle at (0.0355, 0.62). Axle top / seat / band heights as PLACE_PEG_USD.
PLACE_3AX_BASE_USD = os.path.join(_ASSETS, "factory_gear_base_3axle_chamfer.usd")
PLACE_3AX_BASE_POS = (-0.02025, PLACE_PEG_POS[1], PLACE_PEG_POS[2])
PLACE_3AX_AXLE_XY = {"large": (-0.0555, PLACE_PEG_POS[1]), "medium": (0.0, PLACE_PEG_POS[1]), "small": (0.0355, PLACE_PEG_POS[1])}
# large-axle start poses: the 21 large-gear start poses shifted -55.5 mm in world x (same gripper orientation, local IK,
# scratchpad shift_poses.py), then settled in sim with the large gear (large_settle.py); band poses recorded by the scripted
# insertion onto the large axle of this base (scripted_insert8.py --record_z 0.338..0.333)
PLACE_LOWSTART_LARGE3AX_POSES = os.path.join(_ASSETS, "place_lowstart_large3ax_poses.json")
PLACE_LOWSTART_LARGE3AX_BAND_POSES = os.path.join(_ASSETS, "place_lowstart_large3ax_band_poses.json")
# default joint pose (joint_pos obs reference) = the medium low-start default pose (gear (0, 0.62, 0.50)) shifted -55.5 mm
PLACE_LARGE3AX_DEFAULT_Q = (1.5265, -0.6652, -0.4864, -0.5489, -1.6887, 5.8362)
# arm action offset (action 0) = upright pre-insertion pose over the large axle: median joint pose of the band poses
# (as PLACE_LARGE_ARM_OFFSET for the single-axle peg): 377 poses, gear z 0.332-0.338, xy <= 1 mm of the large axle
PLACE_LARGE3AX_ARM_OFFSET = (1.4822, -0.2171, -1.0946, -0.2678, -1.5661, 5.8312)
_ARM_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def _use_3axle_base(cfg):
    cfg.scene.peg.spawn.usd_path = os.path.abspath(PLACE_3AX_BASE_USD)
    cfg.scene.peg.init_state.pos = PLACE_3AX_BASE_POS
    cfg.scene.peg.init_state.rot = (1.0, 0.0, 0.0, 0.0)


def _retarget_peg(cfg, new_xy):
    """Move every place target from PLACE_PEG_XY to new_xy: reward/observation params peg_xy and the P_pre targets
    (same height), the release action's peg, the fixed command. Returns the changed (term, key) names."""
    old_xy, old_pre = tuple(PLACE_PEG_XY), tuple(PLACE_PRE)
    new_xy = tuple(new_xy); new_pre = (new_xy[0], new_xy[1], PLACE_PRE[2])
    changed = []

    def same(v, ref):
        return isinstance(v, (tuple, list)) and len(v) == len(ref) and all(abs(float(a) - b) < 1e-9 for a, b in zip(v, ref))

    for group in (cfg.rewards, cfg.observations.policy):
        for name, term in vars(group).items():
            params = getattr(term, "params", None)
            if not isinstance(params, dict):
                continue
            for k, v in params.items():
                if same(v, old_xy):
                    params[k] = new_xy; changed.append(f"{name}.{k}")
                elif same(v, old_pre):
                    params[k] = new_pre; changed.append(f"{name}.{k}")
    cfg.actions.gripper_action.peg_xy = new_xy
    changed.append("actions.gripper_action.peg_xy")
    r = cfg.commands.object_pose.ranges
    r.pos_x, r.pos_y = (new_pre[0],) * 2, (new_pre[1],) * 2
    changed.append("commands.object_pose.pos_x/pos_y")
    return changed


@configclass
class UR5ShelfRetrievalPlaceLowStart3AxleEnvCfg(UR5ShelfRetrievalPlaceLowStartEnvCfg):
    """Medium low-start (section 87 recipe, as Place-LowStart-V0) with the 3-axle base instead of the medium-only
    peg. The medium axle sits at the same place (0, 0.62) and height, so targets, poses and band poses are unchanged;
    the empty large / small axles are 55.5 / 35.5 mm to either side. Used to check model_325 on the new base."""

    def __post_init__(self):
        super().__post_init__()
        _use_3axle_base(self)


@configclass
class UR5ShelfRetrievalPlaceLowStartLarge3AxleEnvCfg(UR5ShelfRetrievalPlaceLowStartLargeEnvCfg):
    """Large gear onto the large axle of the 3-axle base. Only the large gear is in the scene (no medium / small gear).
    Same recipe as the medium low-start (section 87: rewards, observations, recentred arm action, latch with grace 18
    and auto release within 4 mm / band 0.326-0.340 / tilt 10 deg, band starts 0.3) and the large-gear settings of
    Place-LowStart-Large-V0 (centred large gear, 26 g, grasp_finger_lo 0.25, finger 0.266). All targets moved to the
    large axle (-0.0555, 0.62); start / band poses, default pose and arm offset (action 0) are over the large axle."""

    def __post_init__(self):
        super().__post_init__()
        _use_3axle_base(self)
        self.place_retargeted = _retarget_peg(self, PLACE_3AX_AXLE_XY["large"])
        ev = self.events.reset_held_low.params
        if not os.environ.get("SHELF_PLACE_LOWSTART_POSES"):
            ev["poses_file"] = os.path.abspath(PLACE_LOWSTART_LARGE3AX_POSES)
            if os.path.exists(PLACE_LOWSTART_LARGE3AX_BAND_POSES):
                ev["band_poses_file"] = os.path.abspath(PLACE_LOWSTART_LARGE3AX_BAND_POSES)
                ev["band_frac"] = float(os.environ.get("SHELF_PLACE_LOWSTART_BAND_FRAC", "0.3"))
            else:  # band poses of the single-axle peg are 55.5 mm off this axle: no band starts until recorded
                ev.pop("band_poses_file", None)
                ev["band_frac"] = 0.0
        self.scene.robot.init_state.joint_pos.update(dict(zip(_ARM_JOINTS, PLACE_LARGE3AX_DEFAULT_Q)))
        self.actions.arm_action.offset = dict(zip(_ARM_JOINTS, PLACE_LARGE3AX_ARM_OFFSET))
        # held large gear (21k-triangle SDF) in closed fingers x 256 envs overflowed the GPU collision stack at the
        # simultaneous first reset ("collisionStackSize buffer overflow ... contacts dropped", up to ~149 MB requested,
        # smoke test 11-26); default 2**26 -> 2**28
        self.sim.physx.gpu_collision_stack_size = 2**28


# ================= low-start Place with the SMALL gear on the 3-axle base (11-26, notes experiments/2026-11-26_small_3axle.md) =================
# Template: Place-LowStart-Large-3Axle-V0 (same rewards, latch / auto release, observations, action scale, collision stack).
# Small gear: centred asset (scripts/make_gear_centered.py --gear small), 4.9 g (11-25 scripted mass test). Start poses: the
# medium start poses with the small gear settled in the hand (fingers 0.629; scratchpad small_settle.py, 63/63 held), i.e.
# over the medium axle, 16-56 mm from the small axle (as in the 11-25 scripted small test). Band poses: scripted insertion
# onto the small axle of this env (scripted_insert_3axle.py --record_z 0.338..0.333).
SMALL_GEAR_CENTERED_USD = os.path.join(_ASSETS, "factory_gear_small_centered.usd")
PLACE_LOWSTART_SMALL3AX_POSES = os.path.join(_ASSETS, "place_lowstart_small3ax_poses.json")
PLACE_LOWSTART_SMALL3AX_BAND_POSES = os.path.join(_ASSETS, "place_lowstart_small3ax_band_poses.json")
PLACE_SMALL_FINGER = 0.629  # finger joint settled on the small gear
# default joint pose (joint_pos obs reference) = the medium low-start default pose shifted +35.5 mm (over the small axle)
PLACE_SMALL3AX_DEFAULT_Q = (1.3719, -0.6477, -0.5321, -0.5372, -1.6674, 5.6822)
# arm action offset (action 0) = upright pre-insertion pose over the small axle: median joint pose of the band poses
# (378 poses, gear z 0.332-0.338, xy <= 1 mm of the small axle, tilt <= 0.25 deg)
PLACE_SMALL3AX_ARM_OFFSET = (1.3363, -0.2179, -1.0942, -0.2627, -1.5689, 5.7396)


@configclass
class UR5ShelfRetrievalPlaceLowStartSmall3AxleEnvCfg(UR5ShelfRetrievalPlaceLowStartEnvCfg):
    """Small gear onto the small axle (0.0355, 0.62) of the 3-axle base. Only the small gear is in the scene. Same recipe
    as Place-LowStart-Large-3Axle-V0; small-gear settings: centred small gear, 4.9 g, finger 0.629, start poses over the
    medium axle with the small gear in hand. Only difference in the release: after the auto release the finger target
    opens linearly from 0.63 to 0 over 25 steps (0.5 s) instead of at once (11-25 scripted: 4.9 g alone 61/63 at once,
    63/63 with the 25-step ramp)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.object.spawn.usd_path = os.path.abspath(SMALL_GEAR_CENTERED_USD)
        self.scene.object.spawn.mass_props.mass = 0.0049
        _use_3axle_base(self)
        self.place_retargeted = _retarget_peg(self, PLACE_3AX_AXLE_XY["small"])
        ev = self.events.reset_held_low.params
        ev["finger_pos"] = PLACE_SMALL_FINGER
        if not os.environ.get("SHELF_PLACE_LOWSTART_POSES"):
            ev["poses_file"] = os.path.abspath(PLACE_LOWSTART_SMALL3AX_POSES)
            if os.path.exists(PLACE_LOWSTART_SMALL3AX_BAND_POSES):
                ev["band_poses_file"] = os.path.abspath(PLACE_LOWSTART_SMALL3AX_BAND_POSES)
                ev["band_frac"] = float(os.environ.get("SHELF_PLACE_LOWSTART_BAND_FRAC", "0.3"))
            else:  # medium band poses hold the medium gear on another axle: no band starts until recorded
                ev.pop("band_poses_file", None)
                ev["band_frac"] = 0.0
        self.scene.robot.init_state.joint_pos.update(dict(zip(_ARM_JOINTS, PLACE_SMALL3AX_DEFAULT_Q)))
        if PLACE_SMALL3AX_ARM_OFFSET is not None:
            self.actions.arm_action.offset = dict(zip(_ARM_JOINTS, PLACE_SMALL3AX_ARM_OFFSET))
        self.actions.gripper_action.open_ramp_steps = 25
        self.actions.gripper_action.open_ramp_from = 0.63
        # large 3-axle env: 2**28; the small-gear smoke test (11-26) still overflowed once at the first reset (needed
        # ~279 MB > 268 MB, "contacts dropped") -> 2**29
        self.sim.physx.gpu_collision_stack_size = 2**29


# ================= carry fine-tune with grasp-angle fixes (11-26, notes experiments/2026-11-26_large_carry.md) =================
# Base = the env model_4123 was trained on: Place-CarryTilt-V0 with SHELF_CARRY_HOLD=orig, SHELF_CARRY_TILT=none (written out
# here instead of read from env vars). Diagnosis (11-26, model_4123): the in-hand angle (gear axis vs gripper approach
# axis) is set at the grasp and the lift and does not change during the turn or the deceleration; ~96 % of grasps (medium
# and large) start by knocking the gear over: an inner finger hits the gear rim ~18 mm up while the EE sweeps sideways at
# ~1.2 m/s about 40 mm above the gear root with the fingers half closed. The policy has no gear-orientation input.
# Fixes: (1) gear axis observation (3, appended last: checkpoints need the first layer widened, scratchpad widen_ckpt.py);
# (2) in-hand angle cost while the gear is held and lifted (whole carry); (3) horizontal EE speed cost near a gear still on
# the floor and not held. No tip penalty / termination: tipping happens before ~96 % of grasps, also the medium grasps
# that end flat, so it would penalise the policy's only grasp strategy rather than the outcome (in-hand angle).
CARRYFIX_INHAND_W = -2.5  # x angle/90 per step: 80 deg -> -2.2/step (< grasp_hold 3 inside shelf 1, so holding stays positive)
CARRYFIX_SPEED_W = -5.0  # x (v_h - 0.3 m/s): the diagnosed 1.2 m/s sweep -> -4.5/step for the few steps near the gear


@configclass
class UR5ShelfRetrievalPlaceCarryFixEnvCfg(UR5ShelfRetrievalPlaceEnvCfg):
    """Place (full carry) with the model_4123 hold terms (main12: grasp_hold everywhere, lifting terms out of shelf 1 and off
    within 3 cm of the peg) + gear-axis observation + in-hand angle cost + pre-grasp approach-speed cost. Medium gear."""

    def __post_init__(self):
        super().__post_init__()
        # = Place-CarryTilt-V0, SHELF_CARRY_HOLD=orig, SHELF_CARRY_TILT=none (model_4123)
        self.rewards.grasp_hold.func = mdp.object_grasped
        self.rewards.grasp_hold.params.pop("x_min", None)
        for _name in ("lifting_object", "grasp_lift_progress"):
            prm = getattr(self.rewards, _name).params
            prm.pop("x_min", None)
            prm["gate_radius"] = 0.03
            prm["x_off"] = PLACE_X_OUT
        finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
        self.observations.policy.gear_axis = ObsTerm(func=mdp.object_axis_in_robot_root_frame)
        self.rewards.inhand_angle = RewTerm(func=mdp.place_inhand_angle_held, weight=CARRYFIX_INHAND_W, params={"finger_cfg": finger})
        self.rewards.approach_speed = RewTerm(func=mdp.place_approach_speed, weight=CARRYFIX_SPEED_W, params={"finger_cfg": finger})


@configclass
class UR5ShelfRetrievalPlaceCarryFixLargeEnvCfg(UR5ShelfRetrievalPlaceCarryFixEnvCfg):
    """As Place-CarryFix-V0 with the large gear: centred large gear USD, 26 g, grasp check finger lower bound 0.25 (as the
    other large envs: the large gear is held at finger 0.27-0.60 by model_4123)."""

    grasp_finger_lo: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        self.scene.object.spawn.usd_path = os.path.abspath(LARGE_GEAR_CENTERED_USD)
        self.scene.object.spawn.mass_props.mass = 0.026


@configclass
class UR5ShelfRetrievalPlaceCarryFixSmallEnvCfg(UR5ShelfRetrievalPlaceCarryFixEnvCfg):
    """As Place-CarryFix-V0 with the small gear (11-27, notes experiments/2026-11-27_small_carry.md): centred small gear
    USD, 4.9 g. Resumed from the medium CarryFix model_4600.

    grasp_finger_lo 0.50 (default 0.30): the small gear (22 mm) is held at finger 0.55-0.67 (p10-p99, medium CarryFix
    model_4600 diagnosis); at 0.30-0.50 the fingers are 30-55 mm apart and touch nothing, but the gear lies within the
    10 cm grasp-check radius, so with 0.30 the grasp mask was set in 99 % of envs while 51 % lifted the gear. 0.50 keeps
    92 % of the physically held steps. Upper bound 0.70 kept (0.1 % of held steps above it).
    Gripper action unchanged (target 0.4 + 0.4 a, clip 0-0.8): closing to 0.8 squeezes the small gear by ~0.2 beyond
    contact, about the same margin as the medium gear (held ~0.5); a different mapping would change what the resumed
    policy's gripper output means."""

    grasp_finger_lo: float = 0.50

    def __post_init__(self):
        super().__post_init__()
        self.scene.object.spawn.usd_path = os.path.abspath(SMALL_GEAR_CENTERED_USD)
        self.scene.object.spawn.mass_props.mass = 0.0049
        # small gear on Place-V0 overflowed the default stack (needed ~67 MB at 256 envs, 11-26 grasp test)
        self.sim.physx.gpu_collision_stack_size = 2**28


# ================= CarryFix2: grasp without wall pushing (11-28, notes experiments/2026-11-28_carryfix2_large.md) =================
CARRYFIX2_WALL_W = -2.0  # x 0..1 per step with the gear at / pressed into a shelf-1 wall (pushing lasts tens of steps)
CARRYFIX2_VERT_W = 1.0  # x |cos| gripper axis vs vertical, near and above the gear still on the floor (< grasp_hold 3/step)
CARRYFIX2_LIP_W = -3.0  # x 0..1 gripper bodies / gear in the 6 cm under the shelf-1 ceiling at the front lip
CARRYFIX2_LIP_BODIES = ["wrist_3_link", "left_outer_knuckle", "right_outer_knuckle", "left_inner_finger", "right_inner_finger"]


@configclass
class UR5ShelfRetrievalPlaceCarryFix2LargeEnvCfg(UR5ShelfRetrievalPlaceCarryFixLargeEnvCfg):
    """Place-CarryFix-Large-V0 + three grasp-shaping terms (from the 11-27 shelf diagnosis), resumed from model_5700:
    gear-wall contact cost (shelf-1 side / back walls, large gear radius 31 mm), top-down approach reward before the
    grasp, ceiling front-lip cost. Observation / action spaces unchanged (44 obs), so model_5700 loads as is.
    The reset-carry-over fix (mdp.reset_held_at_pose refresh_contacts, 11-28) does not apply here: this env starts
    with the gripper open and the gear on the floor, which the check showed is not affected."""

    def __post_init__(self):
        super().__post_init__()
        finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
        self.rewards.gear_wall = RewTerm(func=mdp.place_gear_wall_contact, weight=CARRYFIX2_WALL_W, params={"radius": 0.031})
        self.rewards.vertical_approach = RewTerm(func=mdp.place_vertical_approach, weight=CARRYFIX2_VERT_W, params={"finger_cfg": finger})
        self.rewards.ceiling_lip = RewTerm(func=mdp.place_ceiling_lip_contact, weight=CARRYFIX2_LIP_W, params={"body_names": CARRYFIX2_LIP_BODIES})


# CarryFix3-Large (11-28): CarryFix2 with the wall-contact cost about 10x stronger. In CarryFix2 the wall term averaged
# -0.15 per second of episode against about +31 per second of positive terms (0.5 %); at -20 it is about -1.5 (5 %),
# the size of the in-hand angle cost, which did change the grasp angle.
CARRYFIX3_WALL_W = -20.0


@configclass
class UR5ShelfRetrievalPlaceCarryFix3LargeEnvCfg(UR5ShelfRetrievalPlaceCarryFix2LargeEnvCfg):
    """Place-CarryFix2-Large-V0 with gear_wall weight -20 (was -2). Everything else unchanged; resumed from CarryFix2 model_8200."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.gear_wall.weight = CARRYFIX3_WALL_W


# ================= InsertFromHandoff-Large (11-28, notes experiments/2026-11-28_insert_handoff.md) =================
# Insertion straight from the carry policy's hand-off (CarryFix3 model_8800: env grasp mask + gear within 3 cm xy of the
# peg), no bridge. Reset = recorded hand-off states (all 12 joints, gear pose; experiments/insert_handoff/record).
HANDOFF_STATES_TRAIN = os.path.expanduser("~/shelf_retrieval/experiments/insert_handoff/record/train.pt")
# 3-axle base with its LARGE axle at the carry target (0, 0.62) (base origin +55.5 mm in x from PLACE_3AX_BASE_POS), so the
# recorded hand-off joint states are used exactly as recorded and the all-RL pipeline needs no shift.
HANDOFF_3AX_BASE_POS = (PLACE_3AX_BASE_POS[0] - PLACE_3AX_AXLE_XY["large"][0], PLACE_PEG_POS[1], PLACE_PEG_POS[2])
# arm action relative to the episode start pose, per-joint scale = ~p95 / 2 of the joint move from a hand-off state to the
# gear upright in the release band (experiments/insert_handoff/need_dq.py, 569 IK solutions: p95 pan 0.52, lift 0.47,
# elbow 0.75, wrist 1 2.06, wrist 2 1.57, wrist 3 1.89 rad), so |action| <= ~2 covers 95 % of the needed moves
HANDOFF_ARM_SCALE = {"shoulder_pan_joint": 0.25, "shoulder_lift_joint": 0.25, "elbow_joint": 0.4,
                     "wrist_1_joint": 1.0, "wrist_2_joint": 0.8, "wrist_3_joint": 1.0}
# gear upright progress weight. 30 at first (100 deg -> 0 = 16.7 x dt 0.02 = 0.33 per episode): attempt 1 (11-28) did not turn
# the gear in 300 iterations, against ~14 per episode for just holding it (reaching 0.67 + grasp_hold 0.49 per s). x10:
# a full turn now pays ~3.3 per episode, more than all the other shaping terms together (descend <= ~0.9)
HANDOFF_UPRIGHT_W = 300.0


@configclass
class UR5ShelfRetrievalPlaceInsertFromHandoffLargeEnvCfg(UR5ShelfRetrievalPlaceLowStartLargeEnvCfg):
    """Large-gear insertion from recorded carry hand-off states (no bridge): Place-LowStart-Large-V0 (rewards, latch with grace
    18 and auto release within 4 mm / band 0.326-0.340 / tilt 10 deg, targets at (0, 0.62)) with
    - the 3-axle base, large axle at (0, 0.62) (HANDOFF_3AX_BASE_POS), collision stack 2**28 as the 3-axle large env;
    - reset from recorded hand-off states (mdp.reset_held_from_states, refresh_contacts on) instead of the low-start poses;
    - + gear axis observation (as CarryFix, appended last: 43 -> 46);
    - arm action relative to the episode start pose with per-joint scale HANDOFF_ARM_SCALE (was: fixed upright pose +- 0.1);
    - + gear upright progress reward (HANDOFF_UPRIGHT_W)."""

    def __post_init__(self):
        super().__post_init__()
        _use_3axle_base(self)
        self.scene.peg.init_state.pos = HANDOFF_3AX_BASE_POS
        self.sim.physx.gpu_collision_stack_size = 2**28
        self.events.reset_held_low = None
        self.events.reset_handoff = EventTerm(
            func=mdp.reset_held_from_states, mode="reset",
            params={"states_file": os.environ.get("SHELF_HANDOFF_STATES", HANDOFF_STATES_TRAIN), "refresh_contacts": True},
        )
        self.observations.policy.gear_axis = ObsTerm(func=mdp.object_axis_in_robot_root_frame)
        a = self.actions.arm_action
        self.actions.arm_action = mdp.EpisodeStartRelativeJointPositionActionCfg(
            asset_name=a.asset_name, joint_names=list(HANDOFF_ARM_SCALE), scale=dict(HANDOFF_ARM_SCALE))
        self.rewards.gear_upright = RewTerm(func=mdp.place_gear_upright_progress, weight=HANDOFF_UPRIGHT_W)


# ================= InsertFromHandoff V1 (11-29, experiments/2026-11-29_insert_handoff_v1.md) =================
# one-shot release-quality reward weight (x dt 0.02: 20 for a centred, upright gear at rest on the release step; drop penalty
# is -1000 x dt = -20, a seat ~2 per step)
HANDOFF_V1_RELEASE_Q_W = 1000.0


@configclass
class UR5ShelfRetrievalPlaceInsertFromHandoffLargeV1EnvCfg(UR5ShelfRetrievalPlaceInsertFromHandoffLargeEnvCfg):
    """InsertFromHandoff V0 (hand-off state resets with refresh_contacts, gear-axis observation, episode-start-relative arm
    action, gear upright reward, 3-axle base) with the gripper taken out of the policy:
    - gripper_action = AutoReleaseGripperAction: no policy input (action 7 -> 6, last-action observation 7 -> 6, observations
      46 -> 45); the automatic release rule and values are unchanged (as the 3-axle large env / model_3200: grace 18 steps,
      gear within 4 mm of the axle, root z 0.326-0.340, tilt < 10 deg);
    - gripper_raw penalty removed (there is no gripper output);
    - + one-shot release-quality reward on the latch step (more for a gear centred, upright and at rest).
    release_on_axle is kept: the first run (11-29, run a) replaced it with the quality reward and the release rate fell from
    12-19 % (V0) to 4-10 % with seated flat at 2-5 %, since release_on_axle was the main reward for releasing at all."""

    def __post_init__(self):
        super().__post_init__()
        g = self.actions.gripper_action
        self.actions.gripper_action = mdp.AutoReleaseGripperActionCfg(
            asset_name=g.asset_name, joint_names=g.joint_names, scale=g.scale, use_default_offset=g.use_default_offset,
            offset=g.offset, clip=g.clip, latch_below=g.latch_below, open_target=g.open_target, peg_xy=tuple(g.peg_xy),
            band_max_xy=g.band_max_xy, band_z_min=g.band_z_min, band_z_max=g.band_z_max, seat_z_max=g.seat_z_max,
            latch_grace_steps=g.latch_grace_steps, grace_target=g.grace_target, latch_max_xy=g.latch_max_xy,
            auto_release=True, auto_max_tilt_deg=g.auto_max_tilt_deg, open_ramp_steps=g.open_ramp_steps,
            open_ramp_from=g.open_ramp_from,
        )
        self.rewards.gripper_raw = None
        self.rewards.release_quality = RewTerm(func=mdp.place_release_quality, weight=HANDOFF_V1_RELEASE_Q_W)


# ================= InsertFromBridge-Large (11-29, experiments/2026-11-29_insert_bridge.md) =================
# RL insertion from the end of the scripted bridge (CarryFix3 model_8800 carry -> bridge: gear axis turned vertical, gear moved
# to 0.48 m over the peg), states recorded with pipeline_shelf.py RECORD_BRIDGE (experiments/insert_bridge/record).
BRIDGE_STATES_TRAIN = os.path.expanduser("~/shelf_retrieval/experiments/insert_bridge/record/train.pt")
# episode: the pipeline's 12 s minus the carry + bridge (hand-off at step ~77 + 150 bridge steps = ~227 of 600 steps)
BRIDGE_EPISODE_S = 7.5


@configclass
class UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg(UR5ShelfRetrievalPlaceLowStartLargeEnvCfg):
    """Large-gear RL insertion from recorded bridge-end states: Place-LowStart-Large-V0 recipe (rewards, observations, arm
    action = upright pre-insertion pose over the axle (PLACE_LARGE_ARM_OFFSET) + 0.1 rad x action, as model_3200) with
    - the 3-axle base, large axle at (0, 0.62) (HANDOFF_3AX_BASE_POS, as the pipeline's BASE3AX scene), collision stack 2**28;
    - reset from recorded bridge-end states (mdp.reset_held_from_states, refresh_contacts on) instead of the low-start poses;
    - + gear axis observation (as CarryFix, appended last);
    - gripper out of the policy (AutoReleaseGripperAction as InsertFromHandoff V1): the automatic release rule and values are
      unchanged (grace 18, 4 mm, root z 0.326-0.340, tilt < 10 deg); gripper_raw penalty removed. Observations 45, actions 6;
    - episode BRIDGE_EPISODE_S (the time left in the pipeline after the bridge)."""

    def __post_init__(self):
        super().__post_init__()
        _use_3axle_base(self)
        self.scene.peg.init_state.pos = HANDOFF_3AX_BASE_POS
        self.sim.physx.gpu_collision_stack_size = 2**28
        self.episode_length_s = BRIDGE_EPISODE_S
        self.events.reset_held_low = None
        self.events.reset_bridge = EventTerm(
            func=mdp.reset_held_from_states, mode="reset",
            params={"states_file": os.environ.get("SHELF_BRIDGE_STATES", BRIDGE_STATES_TRAIN), "refresh_contacts": True},
        )
        self.observations.policy.gear_axis = ObsTerm(func=mdp.object_axis_in_robot_root_frame)
        g = self.actions.gripper_action
        self.actions.gripper_action = mdp.AutoReleaseGripperActionCfg(
            asset_name=g.asset_name, joint_names=g.joint_names, scale=g.scale, use_default_offset=g.use_default_offset,
            offset=g.offset, clip=g.clip, latch_below=g.latch_below, open_target=g.open_target, peg_xy=tuple(g.peg_xy),
            band_max_xy=g.band_max_xy, band_z_min=g.band_z_min, band_z_max=g.band_z_max, seat_z_max=g.seat_z_max,
            latch_grace_steps=g.latch_grace_steps, grace_target=g.grace_target, latch_max_xy=g.latch_max_xy,
            auto_release=True, auto_max_tilt_deg=g.auto_max_tilt_deg, open_ramp_steps=g.open_ramp_steps,
            open_ramp_from=g.open_ramp_from,
        )
        self.rewards.gripper_raw = None


# ================= Grasp-FromPregrasp-Large (11-30, experiments/2026-11-30_grasp_pregrasp.md) =================
# Short grasp for the cuRobo hybrid: start at the pre-grasp pose cuRobo plans to (gripper open, pointing down, 10 cm over the
# gear root) with an arrival error, grasp, lift 5 cm and hold 10 steps. Taking the gear out of the shelf is cuRobo's part.
# Episode 4 s (200 steps): the scripted vertical grasp (experiments/shelf_diag/vgrasp.py: descend 10 cm at 1.5 mm/step ~60
# steps, close 40, lift 5 cm at 2 mm/step ~25, hold 10) takes ~135 steps; 200 leaves ~1.5x that, vs 600 for the full carry.
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402

GP_EPISODE_S = 4.0
GP_SUCCESS_W = 50.0  # success bonus x (0.3 .. 1 by in-hand angle): 15-50 per episode, > the shaping sum (~10-20 per episode)
GP_FAIL_W = -5.0  # push / tip termination


@configclass
class UR5ShelfRetrievalGraspFromPregraspLargeEnvCfg(UR5ShelfRetrievalPlaceCarryFixLargeEnvCfg):
    """Place-CarryFix-Large-V0 scene, gear (large, 26 g), gear spawn randomisation, observations (44, gear axis included) and
    actions unchanged, with
    - reset: arm by IK to 10 cm over the gear root (+-5 mm xy, +-5 mm z, gripper yaw +-30 deg around the reset yaw), gripper
      open (mdp.reset_arm_pregrasp, after the gear reset);
    - success termination: held (grasp mask + gear within 5 cm of the EE point) and lifted >= 5 cm for 10 consecutive steps;
    - failure terminations (small penalty): gear slid > 2 cm horizontally before success; gear tilted >= 20 deg near the floor;
    - rewards: reaching, grasp hold, lift progress / lifted (5 cm), top-down approach, approach speed cost, in-hand angle cost,
      success bonus larger for a smaller in-hand angle; all carry / peg / insertion / waypoint terms removed;
    - episode GP_EPISODE_S."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = GP_EPISODE_S
        finger = SceneEntityCfg("robot", joint_names=["finger_joint"])
        self.events.reset_arm_pregrasp = EventTerm(func=mdp.reset_arm_pregrasp, mode="reset")
        keep = {"reaching_object", "grasp_hold", "action_rate", "joint_vel", "inhand_angle", "approach_speed", "ee_below_floor"}
        for name in list(vars(self.rewards)):
            if not name.startswith("_") and name not in keep:
                setattr(self.rewards, name, None)
        self.rewards.grasp_hold = RewTerm(func=mdp.object_grasped, weight=3.0, params={"finger_cfg": finger})
        self.rewards.grasp_lift_progress = RewTerm(
            func=mdp.object_grasp_lift_progress, weight=5.0, params={"rest_height": 0.195, "max_rise": 0.05, "finger_cfg": finger})
        self.rewards.lifting_object = RewTerm(
            func=mdp.object_lifted_and_grasped, weight=15.0, params={"minimal_height": 0.245, "finger_cfg": finger})
        self.rewards.vertical_approach = RewTerm(func=mdp.place_vertical_approach, weight=1.0, params={"finger_cfg": finger})
        self.rewards.success_bonus = RewTerm(func=mdp.gp_success_bonus, weight=GP_SUCCESS_W)
        self.rewards.fail_event = RewTerm(func=mdp.gp_fail_event, weight=GP_FAIL_W)
        self.terminations.gp_success = DoneTerm(func=mdp.gp_success)
        self.terminations.gp_pushed = DoneTerm(func=mdp.gp_pushed)
        self.terminations.gp_tipped = DoneTerm(func=mdp.gp_tipped)


# ================= CarryFix4-Large (11-30, experiments/2026-11-30_carryfix4_large.md) =================
# CarryFix3 (task, rewards, observations, actions unchanged; resumed from model_8800) + pre-lift push limit with a curriculum
# (10 -> 7 -> 5 -> 4 -> 3 cm, rules in mdp/carryfix4.py) + in-hand angle bonus at the lift moment.
# Bonus 30 x exp(-angle / 15 deg) once per episode: 30 at 0 deg, 11 at 15 deg, 4 at 30 deg. The in-hand cost of CarryFix (-2.5 x
# angle / 90 per s held) over a ~5 s carry is -2.1 at 15 deg, -4.2 at 30 deg, so the bonus makes a straight grasp clearly worth more.
# Push penalty -5 once: small next to what the episode loses by ending (grasp / carry rewards).
from isaaclab.managers import CurriculumTermCfg as CurrTerm  # noqa: E402

CF4_LIFT_BONUS_W = 30.0
CF4_PUSH_W = -5.0


@configclass
class CarryFix4CurriculumCfg:
    push_limit_cm = CurrTerm(func=mdp.cf4_push_curriculum)


@configclass
class UR5ShelfRetrievalPlaceCarryFix4LargeEnvCfg(UR5ShelfRetrievalPlaceCarryFix3LargeEnvCfg):
    """Place-CarryFix3-Large-V0 + pre-lift push termination (curriculum limit) + lift in-hand bonus. 44 obs / 7 actions as before."""

    def __post_init__(self):
        super().__post_init__()
        self.events.cf4_reset = EventTerm(func=mdp.cf4_reset, mode="reset")
        self.terminations.cf4_pushed = DoneTerm(func=mdp.cf4_pushed)
        self.rewards.cf4_push = RewTerm(func=mdp.cf4_push_event, weight=CF4_PUSH_W)
        self.rewards.cf4_lift_bonus = RewTerm(func=mdp.cf4_lift_bonus, weight=CF4_LIFT_BONUS_W)
        self.curriculum = CarryFix4CurriculumCfg()


# ================= Reorient-FromHandoff-Large (11-30, experiments/2026-11-30_reorient.md) =================
# All-RL replacement of the scripted bridge: from the recorded carry hand-off states (model_8800), turn the gear upright and
# bring it, at rest, into the range of start states InsertFromBridge (model_5700) was trained on (target values in
# mdp/reorient.py, from the bridge-end states the bridge reached). The gripper stays closed (no policy output, no release).
REORIENT_EPISODE_S = 4.0  # 200 steps; the scripted bridge takes 150
REORIENT_SUCCESS_W = 40.0
REORIENT_FAIL_W = -40.0  # drop / slip, once (> the success bonus, so risky turns do not pay)


@configclass
class UR5ShelfRetrievalReorientFromHandoffLargeEnvCfg(UR5ShelfRetrievalPlaceInsertFromHandoffLargeV1EnvCfg):
    """InsertFromHandoff V1 scene / reset (recorded hand-off states, refresh_contacts), observations (45, gear axis included)
    and arm action (episode-start pose + HANDOFF_ARM_SCALE x action, 6 outputs), with
    - gripper held closed all episode (AutoReleaseGripperAction with an empty release band: no policy output, never opens);
    - all insertion rewards removed; new: progress to the target point (gear root at (axle xy, 0.479)), tilt decrease, wrist
      pose (arm joints into the target box), fine closeness near the target, success bonus, drop / slip penalties;
    - terminations: success (target range at rest for 10 steps), drop, slip (+ time-out, blowup, floor drop as before);
    - episode REORIENT_EPISODE_S."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = REORIENT_EPISODE_S
        g = self.actions.gripper_action
        g.band_z_min, g.band_z_max = 9.0, -9.0  # empty band: the auto release never fires, the gripper stays at grace_target (closed)
        for name in list(vars(self.rewards)):
            if name not in ("action_rate", "joint_vel") and getattr(self.rewards, name) is not None:
                setattr(self.rewards, name, None)
        self.events.ro_reset = EventTerm(func=mdp.ro_reset, mode="reset")
        self.terminations.ro_success = DoneTerm(func=mdp.ro_success)
        self.terminations.ro_dropped = DoneTerm(func=mdp.ro_dropped)
        self.terminations.ro_slipped = DoneTerm(func=mdp.ro_slipped)
        self.rewards.ro_dist = RewTerm(func=mdp.ro_progress, weight=100.0, params={"key": "d", "max_step": 0.01})  # 0.1 m -> 10
        self.rewards.ro_tilt = RewTerm(func=mdp.ro_progress, weight=0.1, params={"key": "tilt", "max_step": 5.0})  # 100 deg -> 10
        self.rewards.ro_pose = RewTerm(func=mdp.ro_progress, weight=3.0, params={"key": "exc", "max_step": 0.2})  # ~3.5 rad -> ~10
        self.rewards.ro_fine_pos = RewTerm(func=mdp.ro_progress, weight=5.0, params={"key": "fd"})  # 0 -> 2 near the target: 10
        self.rewards.ro_fine_tilt = RewTerm(func=mdp.ro_progress, weight=5.0, params={"key": "ft"})  # 0 -> 1 near upright: 5
        self.rewards.ro_success = RewTerm(func=mdp.ro_event, weight=REORIENT_SUCCESS_W, params={"key": "succ"})
        self.rewards.ro_drop = RewTerm(func=mdp.ro_event, weight=REORIENT_FAIL_W, params={"key": "drop"})
        self.rewards.ro_slip = RewTerm(func=mdp.ro_event, weight=REORIENT_FAIL_W, params={"key": "slip"})


# Reorient V1 (12-01): V0 (from V1 model_5900) moved the gear to the target point but stopped turning it (held-out closest tilt
# p50 52.8 -> 56.5 deg over 300 iterations, 0 % success): position progress (100 / m: ~9 for the ~9 cm move) out-paid turning
# (0.1 / deg). Here turning dominates: tilt 0.5 / deg (100 deg -> 50), position 30 / m, fine tilt 15; drop / slip -60 so a fast
# turn that slips at the end still loses (+50 - 60).
@configclass
class UR5ShelfRetrievalReorientFromHandoffLargeV1EnvCfg(UR5ShelfRetrievalReorientFromHandoffLargeEnvCfg):
    """Reorient V0 with turn-first reward weights (see the comment above); env, observations, actions, success unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.ro_tilt.weight = 0.5
        self.rewards.ro_dist.weight = 30.0
        self.rewards.ro_fine_tilt.weight = 15.0
        self.rewards.ro_drop.weight = -60.0
        self.rewards.ro_slip.weight = -60.0


# Reorient V2 (12-01): V1 turned the gear (closest tilt p50 ~25 deg, 29 % within 2 deg) but never at the target height: at its
# closest tilt the gear root sat at ~0.39 m (target 0.479), 0 % inside the height range, xy within 4 mm 5.5 %. The tilt term
# (50 per full turn) out-paid the ~9 cm height loss (30 / m = 2.7). V2 adds a joint-closeness progress term,
# exp(-d / 3 cm) x exp(-tilt / 10 deg) (0 -> 1 pays 30), and raises position back to 60 / m.
@configclass
class UR5ShelfRetrievalReorientFromHandoffLargeV2EnvCfg(UR5ShelfRetrievalReorientFromHandoffLargeV1EnvCfg):
    """Reorient V1 + joint-closeness progress term (ro_joint) and position weight 60; env, observations, actions, success unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.ro_dist.weight = 60.0
        self.rewards.ro_joint = RewTerm(func=mdp.ro_progress, weight=30.0, params={"key": "fj"})


# Reorient V3 (12-01): V2 + success range from the InsertFromBridge model_5700 tolerance study (experiments/reorient/tolerance,
# one error at a time on held-out bridge-end states, seed 42; base 67 % seated). Within ~7 points of base (about 2 x the seed noise):
# tilt <= 15 deg (20 deg: -20), xy <= 30 mm (all tested), height -8 .. +2 cm (-10 cm: -13, +4 cm: -10). Wrist 3 rotated 30 deg: -12.5,
# 90 deg: -17. The joint box stays for pan / lift / elbow / wrist 1 / wrist 2, widened from 0.1 to 0.3 rad (the tilt perturbations moved
# the joints by up to ~0.6 rad at small cost), and is dropped for wrist 3: V2 (model_7350) reaches the geometric range with wrist 3 near
# its hand-off angle (~2.3 rad vs ~5.6 at the bridge end; joint excess p50 2.9 rad where tilt / xy / z were met), the gear is ~round,
# and the yaw test above costs 12-17 points, not a collapse. The real effect is measured end to end.
# Chosen range (a margin inside the flat part): xy <= 20 mm, gear root z 0.40-0.50 m, tilt <= 12 deg.
# At rest: gear speed <= 0.13 m/s as before; the joint-speed test (<= 0.5 rad/s) only on pan / lift / elbow. V2 chatters its wrists in
# place (wrist 3 reads ~3 rad/s while its angle moves 0.07 rad over 90 steps), which the all-joint test reads as motion. 10-step hold.
REORIENT_V3_REGION = {"xy": 0.020, "z": (0.40, 0.50), "tilt": 12.0, "q_margin": 0.30, "q_mask": (True, True, True, True, True, False),
                      "qd_mask": (True, True, True, False, False, False)}


@configclass
class UR5ShelfRetrievalReorientFromHandoffLargeV3EnvCfg(UR5ShelfRetrievalReorientFromHandoffLargeV2EnvCfg):
    """Reorient V2 with the success range REORIENT_V3_REGION (read by mdp.reorient.ro_region); rewards as V2."""

    ro_region: dict = REORIENT_V3_REGION


# ================= InsertFromBridge-Large-V1 (12-01, experiments/2026-12-01_insert_mix.md) =================
# model_5700 fine-tune for the all-RL chain: start states 50/50 from the scripted-bridge ends (insert_bridge/record/train.pt) and
# the Reorient V3 hand-over states (model_10600, V3-range switch or 200-step budget; insert_mix/record), whose arm configuration is
# outside the bridge-end range (wrist 3 ~3 rad off). Arm frame: V0's absolute frame shifted by the part of the start pose outside
# the bridge-end core box (mdp.ClampedStartShiftJointPositionAction; RO_Q_LO / RO_Q_HI = core p1 / p99), so on bridge-end starts
# the policy acts exactly as model_5700 and on hand-over starts action 0 does not swing the arm across. Everything else as V0.
from ...mdp.reorient import RO_Q_HI as _CORE_HI, RO_Q_LO as _CORE_LO  # noqa: E402

INSERT_MIX_TRAIN = os.path.expanduser("~/shelf_retrieval/experiments/insert_mix/record/mix_train.pt")


@configclass
class UR5ShelfRetrievalPlaceInsertFromBridgeLargeV1EnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg):
    """Place-InsertFromBridge-Large-V0 + mixed start states (SHELF_BRIDGE_STATES overrides, default INSERT_MIX_TRAIN) + arm frame
    shifted by the start pose's excess over the bridge-end core box. 45 obs / 6 actions as V0, so model_5700 loads unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", INSERT_MIX_TRAIN)
        g = self.actions.arm_action
        self.actions.arm_action = mdp.ClampedStartShiftJointPositionActionCfg(
            asset_name=g.asset_name, joint_names=g.joint_names, scale=g.scale, offset=g.offset,
            use_default_offset=g.use_default_offset, clip=g.clip, preserve_order=g.preserve_order,
            core_lo=tuple(_CORE_LO), core_hi=tuple(_CORE_HI),
        )


@configclass
class UR5ShelfRetrievalPlaceInsertFromBridgeLargeV2EnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg):
    """12-01: Place-InsertFromBridge-Large-V0 (absolute arm frame, unchanged) + mixed start states (SHELF_BRIDGE_STATES overrides,
    default INSERT_MIX_TRAIN = bridge ends + Reorient V3 hand-overs). Replaces V1: model_5700 on held-out hand-over states seats
    51.6 % in the absolute frame vs 30.1 % in V1's shifted frame (most hand-overs are at the 200-step budget with wrist 3 near 2 pi,
    close enough to the bridge-end range that the absolute frame works; the shift only helps the ~5 % V3-success states)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", INSERT_MIX_TRAIN)


# ================= medium / small gear: Reorient + InsertFromBridge (12-01, experiments/2026-12-01_gear_transfer.md) =================
# Same recipe as large (Reorient V3 -> InsertFromBridge V0 frame), with the gear swapped and the 3-axle base shifted so that gear's
# own axle is at the carry target (0, 0.62) (as the transfer test, pipe_reorient.py BASE3AX_AXLE): all targets stay at (0, 0.62).
# Start states: the gear's recorded carry hand-offs (Reorient) / the gear Reorient's hand-over states (InsertFromBridge),
# experiments/gear_<g>/record (SHELF_HANDOFF_STATES / SHELF_BRIDGE_STATES override).
GEAR_VARIANTS = {
    "medium": dict(usd=MEDIUM_GEAR_CENTERED_USD, mass=0.012, finger_lo=0.30, stack=2**28, ramp=None),
    "small": dict(usd=SMALL_GEAR_CENTERED_USD, mass=0.0049, finger_lo=0.50, stack=2**29, ramp=(25, 0.63)),
}
_GEAR_REC = os.path.expanduser("~/shelf_retrieval/experiments/gear_{}/record/{}.pt")


def _gear_variant(cfg, gear: str):
    v = GEAR_VARIANTS[gear]
    cfg.scene.object.spawn.usd_path = os.path.abspath(v["usd"])
    cfg.scene.object.spawn.mass_props.mass = v["mass"]
    cfg.grasp_finger_lo = v["finger_lo"]
    cfg.scene.peg.init_state.pos = (PLACE_3AX_BASE_POS[0] - PLACE_3AX_AXLE_XY[gear][0], PLACE_PEG_POS[1], PLACE_PEG_POS[2])
    cfg.sim.physx.gpu_collision_stack_size = v["stack"]
    if v["ramp"] is not None:
        cfg.actions.gripper_action.open_ramp_steps, cfg.actions.gripper_action.open_ramp_from = v["ramp"]


@configclass
class UR5ShelfRetrievalReorientFromHandoffMediumV3EnvCfg(UR5ShelfRetrievalReorientFromHandoffLargeV3EnvCfg):
    """Reorient V3 (rewards, V3 success range, actions, observations) with the medium gear on its own axle; hand-off states of
    the medium carry (CarryFix model_4600)."""

    def __post_init__(self):
        super().__post_init__()
        _gear_variant(self, "medium")
        self.events.reset_handoff.params["states_file"] = os.environ.get("SHELF_HANDOFF_STATES", _GEAR_REC.format("medium", "handoff_train"))


@configclass
class UR5ShelfRetrievalReorientFromHandoffSmallV3EnvCfg(UR5ShelfRetrievalReorientFromHandoffLargeV3EnvCfg):
    """As the medium variant with the small gear (CarryFix-Small model_6500 hand-offs)."""

    def __post_init__(self):
        super().__post_init__()
        _gear_variant(self, "small")
        self.events.reset_handoff.params["states_file"] = os.environ.get("SHELF_HANDOFF_STATES", _GEAR_REC.format("small", "handoff_train"))


@configclass
class UR5ShelfRetrievalPlaceInsertFromBridgeMediumEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg):
    """InsertFromBridge V0 (absolute arm frame, auto release, rewards) with the medium gear on its own axle; start states = the
    medium Reorient's hand-over states."""

    def __post_init__(self):
        super().__post_init__()
        _gear_variant(self, "medium")
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", _GEAR_REC.format("medium", "switch_train"))


@configclass
class UR5ShelfRetrievalPlaceInsertFromBridgeSmallEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg):
    """As the medium variant with the small gear; release opening ramp 25 steps (0.5 s) from 0.63 as the small envs."""

    def __post_init__(self):
        super().__post_init__()
        _gear_variant(self, "small")
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", _GEAR_REC.format("small", "switch_train"))


# ================= Reorient V4 (12-01, experiments/2026-12-01_reorient_v4.md) =================
# V3 stands gears held at >= 30 deg in the hand upright (tilt p50 ~1 deg at the hand-over) but leaves them ~5 cm off the axle and
# ~13 cm low (xy p50 50 mm, z p50 0.345 m); model_5700 then seats 16-22 % (30-60 deg) / 6-10 % (60+ deg) of them vs 27 / 20 % after the
# scripted bridge. V4 = V3 + for those episodes only (hand-off in-hand >= 30 deg):
#  - ro_dist_hard: the distance-to-target progress again (weight 60 = V3's ro_dist, so it counts double for hard grasps);
#  - ro_place_hard: per step exp(-xy / 2 cm) * exp(-|z - 0.479| / 4 cm) while upright (<= 12 deg) and held; weight 5 = up to ~20 per
#    episode if kept at the target the whole episode (success bonus 40, V3 progress terms ~10-20).
REORIENT_V4_DIST_HARD_W = 60.0
REORIENT_V4_PLACE_HARD_W = 5.0


@configclass
class UR5ShelfRetrievalReorientFromHandoffLargeV4EnvCfg(UR5ShelfRetrievalReorientFromHandoffLargeV3EnvCfg):
    """Reorient V3 + placement rewards for hard grasps (hand-off in-hand >= 30 deg); success range, actions, observations as V3."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.ro_dist_hard = RewTerm(func=mdp.ro_progress_hard, weight=REORIENT_V4_DIST_HARD_W, params={"key": "d", "max_step": 0.01})
        self.rewards.ro_place_hard = RewTerm(func=mdp.ro_place_hard, weight=REORIENT_V4_PLACE_HARD_W)


# ================= InsertFromHybrid-Large (12-02, experiments/2026-12-02_hybrid_ft.md) =================
# model_5700 fine-tune for the cuRobo hybrid: reset from the states cuRobo delivers (end of the cuRobo path + settle, recorded with
# scripts/curobo/hybrid_pipe.py RECORD_BRIDGE on training seeds 9001-9010, held gears only). Everything else as
# Place-InsertFromBridge-Large-V0 (observations 45, actions 6, auto release), so model_5700 loads as is.
HYBRID_STATES_TRAIN = os.path.expanduser("~/shelf_retrieval/experiments/hybrid_ft/record/train.pt")
HYBRID_EPISODE_S = 5.0  # time left in the 12 s pipeline after the cuRobo segment: p10 / p50 / p90 4.6 / 5.4 / 6.1 s (seed 9001)


@configclass
class UR5ShelfRetrievalPlaceInsertFromHybridLargeEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeLargeEnvCfg):
    """Place-InsertFromBridge-Large-V0 with start states from the cuRobo hybrid (SHELF_BRIDGE_STATES overrides) and episode
    HYBRID_EPISODE_S."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = HYBRID_EPISODE_S
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", HYBRID_STATES_TRAIN)


# ================= CarryNeighbors-Large (12-02, experiments/2026-12-02_neighbors.md) =================
# model_8800 fine-tune with the medium and small gears on the shelf-1 floor (layout C of the sequential-task check,
# experiments/2026-12-02_seq_prep.md: model_8800 moves the medium gear > 20 mm in 98 % of episodes and tips it in 40 %).
# All three gears at their layout-C xy + U(+-1 cm), yaw U(+-15 deg). Neighbour displacement / tilt cost (mdp/neighbors.py) and
# termination (moved > 3 cm or tipped > 30 deg, one-time penalty). The policy does not observe the neighbours (44 obs as model_8800,
# so it loads as is); with a fixed layout it can learn where they are relative to the large gear.
NB_COST_W = -5.0  # x (0..2 per neighbour) per second: both pushed 3 cm -> -10 / s against ~+31 / s of carry rewards
NB_TERM_W = -30.0  # once, at the termination (the episode also loses its remaining carry rewards)


@configclass
class UR5ShelfRetrievalPlaceCarryNeighborsLargeEnvCfg(UR5ShelfRetrievalPlaceCarryFix3LargeEnvCfg):
    """Place-CarryFix3-Large-V0 + medium / small gears on the floor (layout C) + neighbour cost / termination."""

    def __post_init__(self):
        super().__post_init__()
        import copy as _copy
        z0 = float(self.scene.object.init_state.pos[2])
        for name, usd, mass in (("gear_medium", MEDIUM_GEAR_CENTERED_USD, 0.012), ("gear_small", SMALL_GEAR_CENTERED_USD, 0.0049)):
            oc = _copy.deepcopy(self.scene.object)
            oc.prim_path = "{ENV_REGEX_NS}/" + name.replace("gear_", "Gear_")
            oc.spawn.usd_path = os.path.abspath(usd); oc.spawn.mass_props.mass = mass
            oc.init_state.pos = (*mdp.NB_LAYOUT_C[name], z0)
            setattr(self.scene, name, oc)
        self.sim.physx.gpu_collision_stack_size = 2**28
        self.events.reset_object_position = None
        self.events.nb_reset = EventTerm(func=mdp.nb_reset_layout, mode="reset", params={"z": z0, "jitter": 0.01, "yaw_deg": 15.0})
        self.terminations.nb_disturbed = DoneTerm(func=mdp.nb_disturbed)
        self.rewards.nb_push = RewTerm(func=mdp.nb_push_cost, weight=NB_COST_W)
        self.rewards.nb_term = RewTerm(func=mdp.nb_disturb_event, weight=NB_TERM_W)


# ================= InsertFromHybrid-Medium / -Small (12-03, experiments/2026-12-03_hybrid_gears.md) =================
# The gear's insertion policy (Place-InsertFromBridge-<Gear>-V0 frame) fine-tuned from the states the cuRobo hybrid delivers for that
# gear (end of the cuRobo path + settle, hybrid_pipe.py RECORD_BRIDGE, planner v2, training seeds 9001-9012 only), episode
# HYBRID_EPISODE_S as the large variant. Default states experiments/hybrid_<gear>/record/train.pt (SHELF_BRIDGE_STATES overrides).
_HYB_GEAR_REC = os.path.expanduser("~/shelf_retrieval/experiments/hybrid_{}/record/train.pt")


@configclass
class UR5ShelfRetrievalPlaceInsertFromHybridMediumEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeMediumEnvCfg):
    """Place-InsertFromBridge-Medium-V0 with start states from the medium cuRobo hybrid and episode HYBRID_EPISODE_S."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = HYBRID_EPISODE_S
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", _HYB_GEAR_REC.format("medium"))


@configclass
class UR5ShelfRetrievalPlaceInsertFromHybridSmallEnvCfg(UR5ShelfRetrievalPlaceInsertFromBridgeSmallEnvCfg):
    """Place-InsertFromBridge-Small-V0 (0.5 s opening ramp) with start states from the small cuRobo hybrid, episode HYBRID_EPISODE_S."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = HYBRID_EPISODE_S
        self.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", _HYB_GEAR_REC.format("small"))
