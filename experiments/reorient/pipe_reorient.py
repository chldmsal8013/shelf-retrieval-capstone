"""REORIENT COPY (11-30) of shelf_diag/pipeline_shelf.py: + --after reorient_rl = all-RL chain without any script: carry (model_8800) ->
Reorient-FromHandoff RL policy (--reorient, 45 obs / 6 actions, arm target = hand-off joints + HANDOFF_ARM_SCALE x action, gripper
held closed) until the env's success test (mdp/reorient.py: target range at rest for RO_HOLD_STEPS steps) or --ro_steps steps
after the hand-off -> InsertFromBridge policy (--insert, model_5700; as --after bridge_rl, grace counted from the switch) -> the
unchanged automatic release rule. Other modes unchanged (shelf_monitor imported from shelf_diag). Saves per-env reorient
outcome (ro_succ, t_ro, state at the switch) in --out.
SHELF DIAG COPY (11-27) of pipeline_gear.py: + geometric shelf-contact monitor (shelf_monitor.py), first-loss and drop
locations, NO_CEIL=1 removes the shelf-1 ceiling (test-only scene edit); --out saves per-env data + contact events.
TEST COPY (11-26) of scripts/pipeline/full_pipeline.py for the large / small gear: env var GEAR=medium|large|small swaps
only the gear USD (centred assets) and mass (12 / 26 / 4.9 g); grasp check range unchanged. Adds a physical grasp measure
(gear lifted >= 2 cm off the floor and within --phys_r of the EE point), HANDOFF_PHYS=1 (hand-off on the physical grasp instead
of the env grasp mask), per-stage stats, and --video (2x2 tiles of --show envs). Pipeline logic otherwise unchanged.
Full place pipeline (11-25, notes sections 93-94): carry policy -> gear-upright bridge -> scripted insertion.
1. Carry: rsl_rl policy (default: locked model_4123) on Isaac-ShelfRetrieval-Place-V0 until the held gear is within
   --handoff_xy (3 cm) of the peg.
2. Bridge (--bridge_steps 150): --joint_steps (60) joint-space move to the low-start pose, then closed-loop full-orientation
   DLS IK (ur5_fk.py) that turns the GEAR axis vertical (gripper tilted by the in-grasp angle, measured at the start of
   this stage) at <= --rot_rate deg/step and brings the gear to (peg xy, --bridge_z) at <= 2 mm/step.
3. Insertion (--after scripted, default): keep the gear vertical, centre it (xy < 2 mm), descend to root z 0.333, open on the
   low-start auto-release rule (xy < 4 mm, z 0.326-0.340, tilt < 10 deg). --after policy: insertion policy (--insert,
   model_325) with its arm frame shifted by the bridge correction (worse: 7.8-8.2% vs 21.9-22.7% end to end).
Reference (256 envs, 12 s, model_4123, --after scripted --rot_rate 1.5): seated 21.9% (seed 42) / 22.7% (seed 7).
No env/config change: everything is done in this script. Prints RESULT / FEAS lines; --out saves per-env tensors."""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--carry", default=os.path.expanduser("~/locked_checkpoints/place_carry_holdorig_model_4123/model_4123.pt"))
p.add_argument("--insert", default=os.path.expanduser("~/locked_checkpoints/place_lowstart_medium_model_325/model_325.pt"))
p.add_argument("--num_envs", type=int, default=256); p.add_argument("--seed", type=int, default=42)
p.add_argument("--handoff_xy", type=float, default=0.03); p.add_argument("--handoff_zmax", type=float, default=9.0)
p.add_argument("--episode_s", type=float, default=12.0); p.add_argument("--grace", type=int, default=18)
p.add_argument("--out", default=None); p.add_argument("--bridge_steps", type=int, default=150)
p.add_argument("--bridge_z", type=float, default=0.48); p.add_argument("--joint_steps", type=int, default=60); p.add_argument("--rot_rate", type=float, default=1.5)
p.add_argument("--video", default=""); p.add_argument("--show", type=int, nargs="*", default=[0, 1, 2, 3]); p.add_argument("--phys_r", type=float, default=0.05); p.add_argument("--label", default="")
p.add_argument("--eye", type=float, nargs=3, default=[1.25, 1.05, 1.05]); p.add_argument("--lookat", type=float, nargs=3, default=[0.35, 0.30, 0.30])
p.add_argument("--after", choices=["policy", "scripted", "handoff", "bridge_rl", "reorient_rl"], default="scripted"); p.add_argument("--fk_dir", default=os.path.dirname(os.path.abspath(__file__)))
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True
# 11-28 --after handoff: all-RL chain. At the hand-off the InsertFromHandoff policy (--insert, 46 inputs) takes over at once (no
# bridge), arm target = hand-off joints + HANDOFF_ARM_SCALE * action (as Place-InsertFromHandoff-Large-V0), same auto release.
p.add_argument("--reorient", default=None); p.add_argument("--ro_steps", type=int, default=200)
# 12-01 --ro_switch: when the reorient policy hands over to InsertFromBridge.
#  success (default): the env's success test or the --ro_steps budget (as before);
#  best_restore: run the whole budget (or until success), keep a snapshot of the best state seen (lowest score, gear held), and at the
#    switch write that snapshot back (arm joints + velocities, gear pose + velocity) = hand over at the policy's best moment. An oracle
#    (it needs the future), so an upper bound for any stop rule;
#  plateau: causal; switch when the score has not improved by > 2 % for --plateau_k steps (or success / budget), at the current state.
# score = tilt / SC_TILT + xy / SC_XY + |z - 0.479| / SC_Z + arm-box excess / SC_EXC (--score_scales, default 5 deg, 4 mm, 1 cm, 0.3 rad)
p.add_argument("--ro_switch", choices=["success", "best_restore", "plateau"], default="success"); p.add_argument("--plateau_k", type=int, default=20)
p.add_argument("--score_scales", type=float, nargs=4, default=[5.0, 4.0, 1.0, 0.3])
# 12-01 --ro_region xy_m z_lo z_hi tilt_deg q_margin: success range of the reorient switch (default: the mdp/reorient.py RO_* values; V3:
# 0.02 0.40 0.50 12 0.3, from the InsertFromBridge tolerance study)
p.add_argument("--ro_region", type=float, nargs=5, default=None)
p.add_argument("--ro_free_w3", action="store_true")
# 12-01 --ins_frame clampshift: InsertFromBridge-Large-V1 arm frame. Arm target = PLACE_LARGE_ARM_OFFSET + shift + 0.1 * action, shift =
# start q - clamp(start q, RO_Q_LO, RO_Q_HI) (bridge-end core p1/p99), taken at the first insertion step. 0 inside the core = V0 (abs).
p.add_argument("--ins_frame", choices=["abs", "clampshift"], default="abs")
# 12-01 --video_allrl: all-RL video mode (needs --video, --after reorient_rl). --show lists CANDIDATE envs (all rendered, every --video_every
# steps); at the end 4 are picked from this run's own outcomes: a seated one, a failure "held >= 30 deg at hand-off, upright at the switch
# (tilt <= 12) but > 20 mm from the axle, not seated", then the next seated / other candidates. Korean stage labels; --label = banner line.
p.add_argument("--video_allrl", action="store_true"); p.add_argument("--eye2", type=float, nargs=3, default=None); p.add_argument("--lookat2", type=float, nargs=3, default=None); p.add_argument("--video_every", type=int, default=2)  # 12-01 V3: no joint box on wrist 3, joint-speed test on pan / lift / elbow only
a, hy = p.parse_known_args(); a.headless = True
if a.after in ("handoff", "reorient_rl"): a.bridge_steps = 0
# 11-29 --after bridge_rl: carry -> scripted bridge (unchanged) -> InsertFromBridge policy (--insert, 45 inputs, 6 outputs, no gripper
# output) as Place-InsertFromBridge-Large-V0: arm target = PLACE_LARGE_ARM_OFFSET + 0.1 * action (no bridge correction), same auto release.
BRIDGE_OFF = {"shoulder_pan_joint": 1.3919, "shoulder_lift_joint": -0.2154, "elbow_joint": -1.1039, "wrist_1_joint": -0.2603,
              "wrist_2_joint": -1.5652, "wrist_3_joint": 5.7379}  # PLACE_LARGE_ARM_OFFSET (joint_pos_env_cfg.py)
a.enable_cameras = bool(a.video); sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch, numpy as np  # noqa
sys.path.insert(0, a.fk_dir); from ur5_fk import fk_ee  # noqa
from rsl_rl.runners import OnPolicyRunner  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
TASK = os.environ.get("TASK", "Isaac-ShelfRetrieval-Place-V0")  # CarryFix tasks: gear set by the env, use GEAR=keep
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed; cfg.episode_length_s = a.episode_s
# 11-28 option PREGRASP_H=<m> (default off): scripted start. For the first PREGRASP_STEPS steps, DLS IK moves the EE (reset
# orientation: gripper pointing down, reset yaw, gripper open) to PREGRASP_H above the gear root (straight line over
# PREGRASP_STEPS-10 steps, then 10 steps hold), then the carry policy takes over (descend, grasp, carry). The episode is
# lengthened by these steps so the policy still gets --episode_s.
# 11-28 option RECORD_HANDOFF=<file.pt> (default off): save the full state at each hand-off (held by the env grasp mask and
# within --handoff_xy of the peg): all 12 joint positions / velocities, gear pose (env frame) and velocity, EE pose, in-hand
# angle, gear tilt, xy offset to the peg. Pipeline behaviour unchanged.
REC = [] if os.environ.get("RECORD_HANDOFF") else None
# 11-29 option RECORD_BRIDGE=<file.pt> (default off): the same full state at the end of the bridge (step --bridge_steps after the
# hand-off: gear turned vertical over the peg at --bridge_z), for envs still alive, + held flag and hand-off in-hand angle.
RECB = [] if os.environ.get("RECORD_BRIDGE") else None
RECS = [] if os.environ.get("RECORD_SWITCH") else None  # 12-01: full state at the reorient -> insertion switch (bridge-record format)
PRE_H = float(os.environ.get("PREGRASP_H", "0")); PRE_S = int(os.environ.get("PREGRASP_STEPS", "50"))
if PRE_H > 0: cfg.episode_length_s = a.episode_s + PRE_S * cfg.sim.dt * cfg.decimation
_A = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
GEAR = os.environ.get("GEAR", "medium"); _G = {"keep": (os.path.basename(cfg.scene.object.spawn.usd_path), cfg.scene.object.spawn.mass_props.mass), "medium": ("factory_gear_medium_centered.usd", 0.012), "large": ("factory_gear_large_centered.usd", 0.026), "small": ("factory_gear_small_centered.usd", 0.0049)}[GEAR]
cfg.scene.object.spawn.usd_path = _A + _G[0]; cfg.scene.object.spawn.mass_props.mass = _G[1]
if os.environ.get("MASS"): cfg.scene.object.spawn.mass_props.mass = float(os.environ["MASS"])
HPHYS = bool(os.environ.get("HANDOFF_PHYS"))
print("TASK", TASK, "GEAR", GEAR, os.path.basename(cfg.scene.object.spawn.usd_path), cfg.scene.object.spawn.mass_props.mass, "| grasp_finger_lo", getattr(cfg, "grasp_finger_lo", 0.30), "| handoff on", "physical grasp" if HPHYS else "env grasp mask", flush=True)
if a.video:
    for _c in vars(cfg.commands).values():
        if hasattr(_c, "debug_vis"): _c.debug_vis = False
    cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat)
cfg.rewards.action_rate.weight = -0.005
NO_CEIL = bool(os.environ.get("NO_CEIL"))
if NO_CEIL: cfg.scene.shelf_ceiling = None
# 11-28 option BASE3AX=1 (default off): the 3-axle base with its large axle at the peg (0, 0.62), as in
# Place-InsertFromHandoff-Large-V0 (test-only scene edit, for the all-RL vs scripted comparison on the same base)
if os.environ.get("BASE3AX"):
    from shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5 import joint_pos_env_cfg as _jc
    cfg.scene.peg.spawn.usd_path = os.path.abspath(_jc.PLACE_3AX_BASE_USD); cfg.scene.peg.init_state.pos = _jc.HANDOFF_3AX_BASE_POS
    cfg.scene.peg.init_state.rot = (1.0, 0.0, 0.0, 0.0); cfg.sim.physx.gpu_collision_stack_size = 2**28
    # 12-01 option BASE3AX_AXLE=medium|small: shift the base so THAT gear's axle is at the carry target (0, 0.62) instead of the large axle
    # (transfer test of the large Reorient / InsertFromBridge policies to the medium / small gear). Small: collision stack 2**29 as its env.
    _ax = os.environ.get("BASE3AX_AXLE", "large")
    cfg.scene.peg.init_state.pos = (_jc.PLACE_3AX_BASE_POS[0] - _jc.PLACE_3AX_AXLE_XY[_ax][0], _jc.PLACE_PEG_POS[1], _jc.PLACE_PEG_POS[2])
    if _ax == "small": cfg.sim.physx.gpu_collision_stack_size = 2**29
print("BASE3AX", bool(os.environ.get("BASE3AX")), "axle at the target:", os.environ.get("BASE3AX_AXLE", "large") if os.environ.get("BASE3AX") else "-", "| base pos", tuple(cfg.scene.peg.init_state.pos), flush=True)
print("NO_CEIL", NO_CEIL, flush=True)
agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg, render_mode="rgb_array" if a.video else None)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.carry)
carry = runner.get_inference_policy(device="cuda:0")
dev = e.device; N, T = e.num_envs, int(e.max_episode_length)
# insertion actor (deterministic mean), same MLP as rsl_rl: 43 -> 256 -> 128 -> 64 -> 7, ELU
sd = torch.load(a.insert, map_location=dev, weights_only=False)["actor_state_dict"]
L = [torch.nn.Linear(sd["mlp.0.weight"].shape[1], 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, sd["mlp.6.weight"].shape[0])]
NOUT = sd["mlp.6.weight"].shape[0]  # 7 (arm + gripper) or 6 (InsertFromHandoff V1: no gripper output, 45 obs)
ins = torch.nn.Sequential(*L).to(dev); ins.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")}); ins.eval()
robot = e.scene["robot"]; obj = e.scene["object"]; O = e.scene.env_origins
if a.after == "reorient_rl":
    sdr = torch.load(a.reorient, map_location=dev, weights_only=False)["actor_state_dict"]
    ro_net = torch.nn.Sequential(torch.nn.Linear(sdr["mlp.0.weight"].shape[1], 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(),
                                 torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, sdr["mlp.6.weight"].shape[0])).to(dev)
    ro_net.load_state_dict({k[4:]: v for k, v in sdr.items() if k.startswith("mlp.")}); ro_net.eval()
    from shelf_retrieval.tasks.manager_based.shelf_retrieval.mdp import reorient as RO
    print("REORIENT", a.reorient, "| budget", a.ro_steps, "steps | success: xy", RO.RO_XY, "z", RO.RO_Z, "tilt", RO.RO_TILT_DEG, "hold", RO.RO_HOLD_STEPS, "| override (xy z0 z1 tilt q_margin)", a.ro_region, "| switch", a.ro_switch, flush=True)
names = robot.joint_names
LOW_Q0 = {"shoulder_pan_joint": 1.432, "shoulder_lift_joint": -0.651, "elbow_joint": -0.525, "wrist_1_joint": -0.535,
          "wrist_2_joint": -1.676, "wrist_3_joint": 5.742}
LOW_OFF = {"shoulder_pan_joint": 1.3925, "shoulder_lift_joint": -0.2146, "elbow_joint": -1.103, "wrist_1_joint": -0.2597,
           "wrist_2_joint": -1.567, "wrist_3_joint": 5.7387}
q0_place = robot.data.default_joint_pos[0].clone()
q0_low = q0_place.clone()
for i, n in enumerate(names):
    if n in LOW_Q0: q0_low[i] = LOW_Q0[n]
arm = e.action_manager.get_term("arm_action"); arm_ids = arm._joint_ids
arm_names = [names[i] for i in arm_ids] if not isinstance(arm_ids, slice) else names[:6]
INS = os.environ.get("INS", "medium")  # 11-27: insertion policy env for --after policy: medium (LowStart, model_325) | large3ax (LowStart-Large-3Axle, model_3200)
if INS == "large3ax":  # PLACE_LARGE3AX_DEFAULT_Q / PLACE_LARGE3AX_ARM_OFFSET (joint_pos_env_cfg.py)
    _AJ = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    LOW_Q0 = dict(zip(_AJ, (1.5265, -0.6652, -0.4864, -0.5489, -1.6887, 5.8362)))
    LOW_OFF = dict(zip(_AJ, (1.4822, -0.2171, -1.0946, -0.2678, -1.5661, 5.8312)))
    for i, n in enumerate(names):
        if n in LOW_Q0: q0_low[i] = LOW_Q0[n]
RAMP = int(os.environ.get("RAMP", "0")); RAMP_FROM = float(os.environ.get("RAMP_FROM", "0.63"))  # 11-27: release opening ramp (small: 25 steps from 0.63)
print("INS", INS, "| release ramp", RAMP, "steps from", RAMP_FROM, flush=True)
off_low = torch.tensor([LOW_OFF[n] for n in arm_names], device=dev)
off_bridge = torch.tensor([BRIDGE_OFF[n] for n in arm_names], device=dev)
from shelf_retrieval.tasks.manager_based.shelf_retrieval.mdp import reorient as _ROC  # noqa: E402
Q_CORE_LO = torch.tensor(_ROC.RO_Q_LO, device=dev); Q_CORE_HI = torch.tensor(_ROC.RO_Q_HI, device=dev)
_HS = {"shoulder_pan_joint": 0.25, "shoulder_lift_joint": 0.25, "elbow_joint": 0.4, "wrist_1_joint": 1.0, "wrist_2_joint": 0.8, "wrist_3_joint": 1.0}  # HANDOFF_ARM_SCALE
HSCALE = torch.tensor([_HS[n] for n in arm_names], device=dev)
q0p_arm = torch.tensor([float(q0_place[names.index(n)]) for n in arm_names], device=dev)
arm_scale = float(e.cfg.actions.arm_action.scale)
print("arm joints", arm_names, "place scale", arm_scale, "q0_place arm", q0p_arm.tolist(), flush=True)
PEG = torch.tensor([0.0, 0.62], device=dev)
eef = e.scene["ee_frame"]
def zax(q):  # body z axis in world, quat (w, x, y, z)
    w, x, y, z = q.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
def inhand_deg():  # angle between the gear axis and the gripper approach axis (0 = low-start grasp)
    c = (zax(obj.data.root_quat_w) * zax(eef.data.target_quat_w[:, 0, :])).sum(-1).abs().clamp(max=1)
    return torch.rad2deg(torch.acos(c))
def tilt_deg(q):  # gear tilt from upright, quat (w, x, y, z)
    return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
phase = torch.zeros(N, dtype=torch.long, device=dev); q_start = torch.zeros(N, 6, device=dev); bstep = torch.zeros(N, dtype=torch.long, device=dev)
q_low_arm = torch.tensor([LOW_Q0[n] for n in arm_names], device=dev)  # 0 carry, 1 insert
t_hand = torch.full((N,), -1, device=dev); since = torch.zeros(N, dtype=torch.long, device=dev)
ins_shift = torch.zeros(N, 6, device=dev)  # 12-01 --ins_frame clampshift
latched = torch.zeros(N, dtype=torch.bool, device=dev); t_rel = torch.full((N,), -1, device=dev)
last_raw = torch.zeros(N, NOUT, device=dev)
alive = torch.ones(N, dtype=torch.bool, device=dev); seated_any = torch.zeros(N, dtype=torch.bool, device=dev)
ins_any = seated_any.clone(); term = torch.zeros(N, dtype=torch.long, device=dev)
hand_state = torch.full((N, 4), float("nan"), device=dev); bridge_state = torch.full((N, 4), float("nan"), device=dev); rel_state = hand_state.clone(); end_state = hand_state.clone()
xy_after = {}; obs = env.get_observations()
rphase = torch.zeros(N, dtype=torch.long, device=dev); ro_streak = torch.zeros(N, dtype=torch.long, device=dev); ro_since = torch.zeros(N, dtype=torch.long, device=dev)
ro_succ = torch.zeros(N, dtype=torch.bool, device=dev); t_ro = torch.full((N,), -1, device=dev); ro_state = torch.full((N, 5), float("nan"), device=dev)
ro_last = torch.zeros(N, 6, device=dev)
ro_best = torch.full((N,), 1e9, device=dev); ro_best_t = torch.full((N,), -1, device=dev); ro_best_state = torch.full((N, 6), float("nan"), device=dev)
SNAP = dict(q=torch.zeros(N, robot.data.joint_pos.shape[1], device=dev), qd=torch.zeros(N, robot.data.joint_pos.shape[1], device=dev),
            pose=torch.zeros(N, 7, device=dev), vel=torch.zeros(N, 6, device=dev))
ro_noimp = torch.zeros(N, dtype=torch.long, device=dev); n_restored = 0
FJ = robot.find_joints("finger_joint")[0][0]
env_g_ever = torch.zeros(N, dtype=torch.bool, device=dev); phys_streak = torch.zeros(N, dtype=torch.long, device=dev); phys_ever = env_g_ever.clone()
near_ever = env_g_ever.clone(); near3_phys = env_g_ever.clone(); fin_held = []; gz_max = torch.zeros(N, device=dev); first_lift_t = torch.full((N,), -1, device=dev)
FR = []
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/experiments/shelf_diag")); from shelf_monitor import ShelfMonitor  # noqa
MON = ShelfMonitor(e, cfg)
t_loss = torch.full((N,), -1, device=dev); loss_pos = torch.full((N, 3), float("nan"), device=dev); loss_cand = loss_pos.clone(); loss_phase = torch.full((N,), -1, device=dev)
lost_streak = torch.zeros(N, dtype=torch.long, device=dev); drop_pos = loss_pos.clone(); inhand_lift = torch.full((N,), float("nan"), device=dev)
lift_streak = torch.zeros(N, dtype=torch.long, device=dev); lift_ever = torch.zeros(N, dtype=torch.bool, device=dev)  # 11-27: strict grasp (z > 0.25)
from PIL import Image as _Im
PEG_np = PEG.cpu().numpy()
U = np.zeros((N, 3)); OE = np.zeros((N, 3)); QC = np.zeros((N, 6)); TRK = np.zeros(N); LIM = np.zeros(N, bool)
DQ = torch.zeros(N, 6, device=dev); bheld = torch.zeros(N, dtype=torch.bool, device=dev)
lim = robot.data.soft_joint_pos_limits[:, arm_ids].cpu().numpy(); qlo, qhi = lim[..., 0], lim[..., 1]
def resid9(q):
    p_, R = fk_ee(q); return np.r_[p_, R[:, 0], R[:, 2]]
def ik_full(q, p_des, R_des, iters=6, lam=0.02):
    q = q.copy(); tgt = np.r_[p_des, R_des[:, 0], R_des[:, 2]]
    for _ in range(iters):
        r = resid9(q); err = tgt - r
        if np.linalg.norm(err) < 1e-6: break
        J = np.zeros((9, 6))
        for j in range(6):
            dq = np.zeros(6); dq[j] = 1e-5; J[:, j] = (resid9(q + dq) - r) / 1e-5
        q += J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(9), err)
    return q
def rel_cmd(t):  # gripper action after the latch: -1 (open at once) or a linear finger-target ramp RAMP_FROM -> 0 over RAMP steps
    if RAMP <= 0: return torch.full((N,), -1.0, device=dev)
    fr = ((t - t_rel).float() / RAMP).clamp(0, 1); return (RAMP_FROM * (1 - fr) - 0.4) / 0.4
with torch.inference_mode():
    for t in range(T):
        o = obs["policy"] if isinstance(obs, dict) or hasattr(obs, "keys") else obs
        act = carry(obs).clone()
        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - PEG, dim=1); tl = tilt_deg(obj.data.root_quat_w)
        g_pre = g.clone()
        held = getattr(e, "_grasp_streaks", {}).get("grasp", {"mask": torch.zeros(N, dtype=torch.bool, device=dev)})["mask"]
        eep = eef.data.target_pos_w[:, 0, :] - O; phys = (g[:, 2] > 0.215) & (torch.norm(g - eep, dim=1) < a.phys_r)
        phys_streak = torch.where(phys & alive, phys_streak + 1, torch.zeros_like(phys_streak)); pheld = phys_streak >= 10
        lift_streak = torch.where(phys & alive & (g[:, 2] > 0.25), lift_streak + 1, torch.zeros_like(lift_streak))
        _nl = (lift_streak >= 10) & alive & ~lift_ever; inhand_lift[_nl] = inhand_deg()[_nl]; lift_ever |= (lift_streak >= 10) & alive
        env_g_ever |= held & alive; phys_ever |= pheld & alive; gz_max = torch.where(alive, torch.maximum(gz_max, g[:, 2]), gz_max)
        near3_phys |= pheld & alive & (xy < a.handoff_xy)
        if pheld.any(): fin_held.append(robot.data.joint_pos[pheld & alive, FJ])
        if HPHYS: held = pheld
        newh = alive & (phase == 0) & held & (xy < a.handoff_xy) & (g[:, 2] < a.handoff_zmax)
        if newh.any():
            phase[newh] = 1; t_hand[newh] = t; last_raw[newh] = 0.0; q_start[newh] = robot.data.joint_pos[newh][:, arm_ids]
            hand_state[newh] = torch.stack([g[:, 2], xy * 1e3, tl, inhand_deg()], 1)[newh]
            if REC is not None:  # 11-28 option RECORD_HANDOFF: full state at the hand-off step
                REC.append(dict(env=torch.nonzero(newh).flatten().cpu(), t=torch.full((int(newh.sum()),), t), q=robot.data.joint_pos[newh].cpu(),
                                qd=robot.data.joint_vel[newh].cpu(), gear=g[newh].cpu(), gear_quat=obj.data.root_quat_w[newh].cpu(),
                                gear_vel=obj.data.root_vel_w[newh].cpu(), ee=(eef.data.target_pos_w[:, 0, :] - O)[newh].cpu(),
                                ee_quat=eef.data.target_quat_w[:, 0, :][newh].cpu(), inhand=inhand_deg()[newh].cpu(), tilt=tl[newh].cpu(), xy_mm=(xy * 1e3)[newh].cpu()))
        b = alive & (phase == 1) & (bstep < a.bridge_steps)
        bj = b & (bstep < a.joint_steps)  # stage 1: the original joint-space bridge to the low-start pose (well conditioned)
        if bj.any():
            f = ((bstep + 1).float() / max(1, int(a.joint_steps * 0.7))).clamp(max=1.0)[:, None]
            tgt_b = q_start + (q_low_arm - q_start) * f
            act[bj, :6] = ((tgt_b - q0p_arm) / arm_scale)[bj]; act[bj, 6] = 1.0
        b2 = b & ~bj  # stage 2: closed-loop IK, gear axis -> vertical, gear -> (peg xy, bridge_z)
        if b2.any():
            qm = robot.data.joint_pos[:, arm_ids].cpu().numpy(); gm = g.cpu().numpy()
            for i in torch.nonzero(b2).flatten().tolist():
                if bstep[i] == a.joint_steps:  # grasp geometry at hand-off: gear axis and centre in the EE frame
                    pe, Re = fk_ee(qm[i]); gz = zax(obj.data.root_quat_w[i:i+1])[0].cpu().numpy()
                    U[i] = Re.T @ gz; OE[i] = Re.T @ (gm[i] - pe); QC[i] = qm[i].copy()
                pc, Rc = fk_ee(QC[i]); ax = Rc @ U[i]
                ang = np.arccos(np.clip(ax[2], -1, 1))
                if ang > 1e-4:
                    k = np.cross(ax, [0, 0, 1.0]); kn = np.linalg.norm(k)
                    k = k / kn if kn > 1e-8 else np.array([1.0, 0, 0])
                    th = min(ang, np.radians(a.rot_rate)); Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                    Rd = (np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx) @ Rc
                else:
                    Rd = Rc
                gd = np.array([PEG_np[0], PEG_np[1], a.bridge_z]); corr = 0.3 * (gd - gm[i]); n = np.linalg.norm(corr)
                if n > 0.002: corr *= 0.002 / n
                gc = pc + Rc @ OE[i]
                QC[i] = ik_full(QC[i], gc + corr - Rd @ OE[i], Rd)
                TRK[i] = max(TRK[i], float(np.abs(qm[i] - QC[i]).max()))
                LIM[i] |= bool(((QC[i] < qlo[i]) | (QC[i] > qhi[i])).any())
            qct = torch.tensor(QC, device=dev, dtype=torch.float32)
            act[b2, :6] = ((qct - q0p_arm) / arm_scale)[b2]; act[b2, 6] = 1.0
        if b.any():
            bstep[b] += 1
            qct = torch.tensor(QC, device=dev, dtype=torch.float32)
            bd = b & (bstep == a.bridge_steps)
            if bd.any():
                bridge_state[bd] = torch.stack([g[:, 2], xy * 1e3, tl, inhand_deg()], 1)[bd]
                bheld[bd] = held[bd]
                if RECB is not None:  # 11-29 option RECORD_BRIDGE: full state at the end of the bridge
                    RECB.append(dict(env=torch.nonzero(bd).flatten().cpu(), t=torch.full((int(bd.sum()),), t), t_hand=t_hand[bd].cpu(), q=robot.data.joint_pos[bd].cpu(),
                                     qd=robot.data.joint_vel[bd].cpu(), gear=g[bd].cpu(), gear_quat=obj.data.root_quat_w[bd].cpu(),
                                     gear_vel=obj.data.root_vel_w[bd].cpu(), ee=(eef.data.target_pos_w[:, 0, :] - O)[bd].cpu(),
                                     ee_quat=eef.data.target_quat_w[:, 0, :][bd].cpu(), inhand=inhand_deg()[bd].cpu(), inhand_handoff=hand_state[bd, 3].cpu(),
                                     tilt=tl[bd].cpu(), xy_mm=(xy * 1e3)[bd].cpu(), held=held[bd].cpu()))
                DQ[bd] = (qct - q_low_arm)[bd]
        m = alive & (phase == 1) & (bstep >= a.bridge_steps) & ~b
        if m.any() and a.after == "scripted":
            qm = robot.data.joint_pos[:, arm_ids].cpu().numpy(); gm = g.cpu().numpy()
            for i in torch.nonzero(m).flatten().tolist():
                pc, Rc = fk_ee(QC[i]); ax = Rc @ U[i]; ang = np.arccos(np.clip(ax[2], -1, 1))
                if ang > 1e-4:
                    k = np.cross(ax, [0, 0, 1.0]); kn = np.linalg.norm(k); k = k / kn if kn > 1e-8 else np.array([1.0, 0, 0])
                    th = min(ang, np.radians(a.rot_rate)); Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                    Rd = (np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx) @ Rc
                else:
                    Rd = Rc
                zt = 0.333 if (xy[i] < 0.002 and tl[i] < 3.0) else max(gm[i, 2] - 0.001, 0.40)  # descend only when centred
                gd = np.array([PEG_np[0], PEG_np[1], zt]); corr = 0.3 * (gd - gm[i]); n = np.linalg.norm(corr)
                if n > 0.001: corr *= 0.001 / n
                QC[i] = ik_full(QC[i], pc + Rc @ OE[i] + corr - Rd @ OE[i], Rd)
            aligned = (xy < 0.004) & (g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)
            newl = m & ~latched & aligned
            if newl.any():
                t_rel[newl] = t; rel_state[newl] = torch.stack([g[:, 2], xy * 1e3, tl, torch.full_like(xy, t)], 1)[newl]
            latched |= newl
            qct = torch.tensor(QC, device=dev, dtype=torch.float32)
            act[m, :6] = ((qct - q0p_arm) / arm_scale)[m]; act[m, 6] = torch.where(latched, rel_cmd(t), torch.ones_like(xy))[m]; since[m] += 1
        elif m.any() and a.after == "handoff":
            if NOUT == 6:  # V1 layout (45): ..., last arm action (6) 34-39, peg offset 40-41, gear axis 42-44
                oi = torch.cat([o[:, :34], last_raw, torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0), o[:, 41:44]], 1).clone()
            else:
                oi = torch.cat([o[:, :41], torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0), o[:, 41:44]], 1).clone()  # + gear axis (CarryFix obs 41-43)
                oi[:, 34:41] = last_raw
            oi[:, 0:12] = robot.data.joint_pos - q0_low          # joint_pos_rel w.r.t. the low-start default pose (InsertFromHandoff default)
            raw = ins(oi)
            a_arm = (q_start + HSCALE * raw[:, :6] - q0p_arm) / arm_scale
            aligned = (xy < 0.004) & (g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)
            newl = m & ~latched & (since >= a.grace) & aligned
            if newl.any():
                t_rel[newl] = t; rel_state[newl] = torch.stack([g[:, 2], xy * 1e3, tl, torch.full_like(xy, t)], 1)[newl]
            latched |= newl
            act[m, :6] = a_arm[m]; act[m, 6] = torch.where(latched, rel_cmd(t), torch.ones_like(xy))[m]
            last_raw[m] = raw[m]; since[m] += 1
        elif m.any() and a.after == "reorient_rl":
            mr = m & (rphase == 0)
            if mr.any():  # Reorient policy (V1 layout, 45 inputs), gripper closed
                oi = torch.cat([o[:, :34], ro_last, torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0), o[:, 41:44]], 1).clone()
                oi[:, 0:12] = robot.data.joint_pos - q0_low
                raw = ro_net(oi)
                act[mr, :6] = ((q_start + HSCALE * raw[:, :6] - q0p_arm) / arm_scale)[mr]; act[mr, 6] = 1.0
                ro_last[mr] = raw[mr]; ro_since[mr] += 1
            mi = m & (rphase == 1)
            if mi.any():  # InsertFromBridge policy, as --after bridge_rl
                oi = torch.cat([o[:, :34], last_raw, torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0), o[:, 41:44]], 1).clone()
                oi[:, 0:12] = robot.data.joint_pos - q0_low
                raw = ins(oi)
                if a.ins_frame == "clampshift":
                    _qa = robot.data.joint_pos[:, arm_ids]; _n0 = since == 0
                    ins_shift[_n0] = (_qa - torch.minimum(torch.maximum(_qa, Q_CORE_LO), Q_CORE_HI))[_n0]
                a_arm = (off_bridge + ins_shift + 0.1 * raw[:, :6] - q0p_arm) / arm_scale
                aligned = (xy < 0.004) & (g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)
                newl = mi & ~latched & (since >= a.grace) & aligned
                if newl.any():
                    t_rel[newl] = t; rel_state[newl] = torch.stack([g[:, 2], xy * 1e3, tl, torch.full_like(xy, t)], 1)[newl]
                latched |= newl
                act[mi, :6] = a_arm[mi]; act[mi, 6] = torch.where(latched, rel_cmd(t), torch.ones_like(xy))[mi]
                last_raw[mi] = raw[mi]; since[mi] += 1
        elif m.any() and a.after == "bridge_rl":
            # V1 layout (45): joint_pos_rel 0-11, joint_vel 12-23, gear position 24-26, target 27-33, last arm action 34-39,
            # gear offset to the peg 40-41, gear axis 42-44 (the carry env's obs 41-43)
            oi = torch.cat([o[:, :34], last_raw, torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0), o[:, 41:44]], 1).clone()
            oi[:, 0:12] = robot.data.joint_pos - q0_low
            raw = ins(oi)
            if a.ins_frame == "clampshift":
                _qa = robot.data.joint_pos[:, arm_ids]; _n0 = since == 0
                ins_shift[_n0] = (_qa - torch.minimum(torch.maximum(_qa, Q_CORE_LO), Q_CORE_HI))[_n0]
            a_arm = (off_bridge + ins_shift + 0.1 * raw[:, :6] - q0p_arm) / arm_scale
            aligned = (xy < 0.004) & (g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)
            newl = m & ~latched & (since >= a.grace) & aligned
            if newl.any():
                t_rel[newl] = t; rel_state[newl] = torch.stack([g[:, 2], xy * 1e3, tl, torch.full_like(xy, t)], 1)[newl]
            latched |= newl
            act[m, :6] = a_arm[m]; act[m, 6] = torch.where(latched, rel_cmd(t), torch.ones_like(xy))[m]
            last_raw[m] = raw[m]; since[m] += 1
        elif m.any():
            oi = torch.cat([o[:, :41], torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0)], 1).clone()  # CarryFix obs has 3 more (gear axis) at the end
            oi[:, 0:12] = robot.data.joint_pos - q0_low          # joint_pos_rel w.r.t. the low-start default pose
            oi[:, 0:6] -= DQ                                     # shifted by the bridge correction
            oi[:, 34:41] = last_raw                              # the insertion policy's own last action
            if INS == "large3ax":  # model_3200 was trained with the gear / pre-insert target over the large axle (x -0.0555): shift the absolute positions (robot base = env origin, no rotation)
                oi[:, 24] += -0.0555; oi[:, 27] += -0.0555
            raw = ins(oi)
            tgt = off_low + DQ + 0.1 * raw[:, :6]
            a_arm = (tgt - q0p_arm) / arm_scale
            # auto release (low-start rule), counted from the handoff
            aligned = (xy < 0.004) & (g[:, 2] >= 0.326) & (g[:, 2] <= 0.340) & (tl < 10.0)
            newl = m & ~latched & (since >= a.grace) & aligned
            if newl.any():
                t_rel[newl] = t; rel_state[newl] = torch.stack([g[:, 2], xy * 1e3, tl, torch.full_like(xy, t)], 1)[newl]
            latched |= newl
            grip = torch.where(latched, rel_cmd(t), torch.ones_like(xy))
            act[m, :6] = a_arm[m]; act[m, 6] = grip[m]
            last_raw[m] = raw[m]; since[m] += 1
        if PRE_H > 0 and t < PRE_S:  # scripted pre-grasp (option, see top)
            qm = robot.data.joint_pos[:, arm_ids].cpu().numpy()
            if t == 0:
                QP = qm.copy(); PG0 = g.cpu().numpy(); _fk = [fk_ee(q_) for q_ in qm]
                PP0 = np.stack([f_[0] for f_ in _fk]); PR0 = [f_[1] for f_ in _fk]; PT = PG0 + np.array([0.0, 0.0, PRE_H])
            fr = min(1.0, (t + 1) / max(1, PRE_S - 10))
            for i in range(N): QP[i] = ik_full(QP[i], PP0[i] + (PT[i] - PP0[i]) * fr, PR0[i])
            act[:, :6] = (torch.tensor(QP, device=dev, dtype=torch.float32) - q0p_arm) / arm_scale; act[:, 6] = -1.0
            if t == PRE_S - 1:
                _ee = (eef.data.target_pos_w[:, 0, :] - O).cpu().numpy(); _ez = zax(eef.data.target_quat_w[:, 0, :])[:, 2].abs()
                PRE_ERR = np.linalg.norm(_ee - PT, axis=1) * 1e3; PRE_GMOVE = np.linalg.norm(g.cpu().numpy() - PG0, axis=1) * 1e3
                print(f"PREGRASP h {PRE_H} steps {PRE_S} | EE error mm p50/p90/max {np.percentile(PRE_ERR, 50):.1f}/{np.percentile(PRE_ERR, 90):.1f}/{PRE_ERR.max():.1f} | "
                      f"gripper axis |cos| vs vertical min {float(_ez.min()):.4f} | gear moved mm max {PRE_GMOVE.max():.1f} | EE start->target mm p50 {np.median(np.linalg.norm(PT - PP0, axis=1)) * 1e3:.0f}", flush=True)
        obs, _, dones, _ = env.step(act)
        if a.video and a.video_allrl and t % a.video_every != 0:
            pass
        elif a.video:
            vc = e.viewport_camera_controller; tiles = []
            for i in a.show:
                _close = a.video_allrl and a.eye2 is not None and int(phase[i]) == 1  # 12-01: close-up on the axle after the hand-off
                vc.set_view_env_index(i); vc.update_view_location(eye=a.eye2 if _close else a.eye, lookat=a.lookat2 if _close else a.lookat); e.sim.render(); e.sim.render()
                tiles.append(np.asarray(_Im.fromarray(e.render()).resize((1280, 720) if os.environ.get("VIDEO_FULL") == "1" else (640, 360))))  # 12-03 option VIDEO_FULL=1: native 1280x720 tiles
            g2 = (obj.data.root_pos_w - O); FR.append((t, tiles, g2.cpu().numpy(), tilt_deg(obj.data.root_quat_w).cpu().numpy(), phase.cpu().numpy().copy(),
                       bstep.cpu().numpy().copy(), latched.cpu().numpy().copy(), held.cpu().numpy().copy(), seated_any.cpu().numpy().copy(), alive.cpu().numpy().copy(), robot.data.joint_pos[:, FJ].cpu().numpy().copy(), rphase.cpu().numpy().copy()))
        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - PEG, dim=1); tl = tilt_deg(obj.data.root_quat_w)
        d = dones.bool()
        if a.after == "reorient_rl":  # the env's success test (mdp/reorient.py), on the state after this step
            mr = alive & ~d & (phase == 1) & (rphase == 0) & (ro_since >= 1)
            if mr.any():
                qa = robot.data.joint_pos[:, arm_ids]; qda = robot.data.joint_vel[:, arm_ids]
                RXY, RZ0, RZ1, RTL, RQM = a.ro_region if a.ro_region else (RO.RO_XY, RO.RO_Z[0], RO.RO_Z[1], RO.RO_TILT_DEG, RO.RO_Q_MARGIN)
                lo = torch.tensor(RO.RO_Q_LO, device=dev) - RQM; hi = torch.tensor(RO.RO_Q_HI, device=dev) + RQM
                if a.ro_free_w3: lo[5], hi[5] = -1e9, 1e9
                exc = (torch.relu(lo - qa) + torch.relu(qa - hi)).sum(1)
                reg = ((xy <= RXY) & (g[:, 2] >= RZ0) & (g[:, 2] <= RZ1) & (tl <= RTL) & (exc <= 0)
                       & ((qda[:, :3] if a.ro_free_w3 else qda).norm(dim=1) <= RO.RO_QD_MAX) & (obj.data.root_lin_vel_w.norm(dim=1) <= RO.RO_V_MAX))
                ro_streak = torch.where(mr & reg & (ro_since > RO.RO_REF_STEP), ro_streak + 1, torch.zeros_like(ro_streak))
                ok = mr & (ro_streak >= RO.RO_HOLD_STEPS); sw = mr & (ok | (ro_since >= a.ro_steps))
                ST, SXY, SZ, SE = a.score_scales
                gheld = torch.norm(g - (eef.data.target_pos_w[:, 0, :] - O), dim=1) < RO.RO_DROP_M
                sc = tl / ST + xy * 1e3 / SXY + (g[:, 2] - RO.RO_TARGET_Z).abs() * 100 / SZ + exc / SE
                imp = mr & gheld & (ro_since > RO.RO_REF_STEP) & (sc < ro_best)
                ro_noimp = torch.where(mr & gheld & (sc < 0.98 * ro_best), torch.zeros_like(ro_noimp), ro_noimp + 1)
                if imp.any():
                    ro_best = torch.where(imp, sc, ro_best); ro_best_t = torch.where(imp, ro_since.float(), ro_best_t)
                    ro_best_state[imp] = torch.stack([g[:, 2], xy * 1e3, tl, inhand_deg(), qda.norm(dim=1), exc], 1)[imp]
                    SNAP["q"][imp] = robot.data.joint_pos[imp]; SNAP["qd"][imp] = robot.data.joint_vel[imp]
                    SNAP["pose"][imp] = torch.cat([obj.data.root_pos_w, obj.data.root_quat_w], 1)[imp]; SNAP["vel"][imp] = obj.data.root_vel_w[imp]
                if a.ro_switch == "plateau":
                    sw = sw | (mr & (ro_noimp >= a.plateau_k) & (ro_since > RO.RO_REF_STEP + a.plateau_k))
                if a.ro_switch == "best_restore":
                    rs = sw & ~ok & (ro_best < 1e8)  # on success the current state is already in the target range
                    if rs.any():
                        ids = torch.nonzero(rs).flatten()
                        robot.write_joint_state_to_sim(SNAP["q"][ids], SNAP["qd"][ids], env_ids=ids); robot.set_joint_position_target(SNAP["q"][ids], env_ids=ids)
                        obj.write_root_pose_to_sim(SNAP["pose"][ids], env_ids=ids); obj.write_root_velocity_to_sim(SNAP["vel"][ids], env_ids=ids)
                        n_restored += len(ids)
                        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - PEG, dim=1); tl = tilt_deg(obj.data.root_quat_w)
                        qda = robot.data.joint_vel[:, arm_ids]
                        obs = env.get_observations()
                if sw.any():
                    ro_succ |= ok; t_ro[sw] = t; rphase[sw] = 1; since[sw] = 0; last_raw[sw] = 0.0
                    ro_state[sw] = torch.stack([g[:, 2], xy * 1e3, tl, inhand_deg(), qda.norm(dim=1)], 1)[sw]
                    if RECS is not None:
                        RECS.append(dict(env=torch.nonzero(sw).flatten().cpu(), t=torch.full((int(sw.sum()),), t), t_hand=t_hand[sw].cpu(), q=robot.data.joint_pos[sw].cpu(),
                                         qd=robot.data.joint_vel[sw].cpu(), gear=g[sw].cpu(), gear_quat=obj.data.root_quat_w[sw].cpu(),
                                         gear_vel=obj.data.root_vel_w[sw].cpu(), ee=(eef.data.target_pos_w[:, 0, :] - O)[sw].cpu(),
                                         ee_quat=eef.data.target_quat_w[:, 0, :][sw].cpu(), inhand=inhand_deg()[sw].cpu(), inhand_handoff=hand_state[sw, 3].cpu(),
                                         tilt=tl[sw].cpu(), xy_mm=(xy * 1e3)[sw].cpu(), held=(held & gheld)[sw].cpu(), ro_ok=ok[sw].cpu()))
        seat = (xy < 0.002) & (g[:, 2] < 0.310) & (tl < 10.0) & ~d
        seated_any |= seat & alive
        ins_any |= e._grasp_streaks.get("place_inserted", {"mask": torch.zeros_like(d)})["mask"] & alive
        live_end = alive & ~d
        end_state[live_end] = torch.stack([g[:, 2], xy * 1e3, tl, torch.full_like(xy, t)], 1)[live_end]
        nd = d & alive
        live = alive & ~d
        eep2 = eef.data.target_pos_w[:, 0, :] - O; phys2 = (g[:, 2] > 0.215) & (torch.norm(g - eep2, dim=1) < a.phys_r)
        cand = lift_ever & ~phys2 & live & (t_loss < 0) & ((phase == 0) | ((phase == 1) & ~latched))
        loss_cand = torch.where((cand & (lost_streak == 0))[:, None], g, loss_cand)
        lost_streak = torch.where(cand, lost_streak + 1, torch.zeros_like(lost_streak))
        nl = lost_streak >= 5
        t_loss[nl] = t - 4; loss_pos[nl] = loss_cand[nl]; loss_phase[nl] = phase[nl]; lost_streak[nl] = 0
        code = torch.where(~lift_ever, 0, torch.where(t_loss >= 0, 3, torch.where(phase == 1, 2, 1)))
        MON.update(t, live, code, lift_ever)
        if nd.any():
            tm = e.termination_manager
            _dr = nd & tm.get_term("object_dropping"); drop_pos[_dr] = g_pre[_dr]
            term[nd & tm.get_term("object_dropping")] = 2; term[nd & tm.get_term("robot_blowup")] = 3; term[nd & tm.get_term("time_out")] = 1
        alive &= ~d
        if not alive.any(): break
H = t_hand >= 0; R = t_rel >= 0
def q(x): return [round(v, 3) for v in x.float().quantile(torch.tensor([.1, .5, .9], device=x.device)).tolist()] if x.numel() else "-"
fh = torch.cat(fin_held) if fin_held else torch.zeros(1, device=dev)
print(f"STAGE lifted grasp (root z > 0.25, within {a.phys_r*100:.0f} cm of EE, >=10 steps) {lift_ever.float().mean()*100:.1f}%")
print(f"STAGE GEAR {GEAR} N {N} seed {a.seed} | floor grasp: env grasp mask ever {env_g_ever.float().mean()*100:.1f}% | physical grasp (lifted >=2 cm, within {a.phys_r*100:.0f} cm of EE, >=10 steps) {phys_ever.float().mean()*100:.1f}% | gear max z p10/50/90 {q(gz_max)} | finger while physically held p10/50/90 {q(fh)}")
_hs = hand_state[H, 3]
print(f"STAGE INHAND at hand-off: n {int(H.sum())} | <=15 deg {(_hs <= 15).float().mean()*100 if H.any() else 0:.1f}% | 15-30 {((_hs > 15) & (_hs <= 30)).float().mean()*100 if H.any() else 0:.1f}% | >30 {(_hs > 30).float().mean()*100 if H.any() else 0:.1f}% | of all envs <=15: {((hand_state[:, 3] <= 15) & H).float().mean()*100:.1f}% | p50 {float(_hs.median()) if H.any() else float('nan'):.1f}")
print(f"STAGE GEAR {GEAR} reach: physically held within {a.handoff_xy*100:.0f} cm (xy) of the peg {near3_phys.float().mean()*100:.1f}% | handed off ({'physical' if HPHYS else 'env mask'}) {H.float().mean()*100:.1f}% | seated {seated_any.float().mean()*100:.1f}% | drop {(term==2).float().mean()*100:.1f}% blowup {(term==3).float().mean()*100:.1f}%")
print(f"RESULT N {N} episode {a.episode_s}s ({T} steps) handoff_xy {a.handoff_xy} grace {a.grace}")
print(f"RESULT handed off {int(H.sum())} ({H.float().mean()*100:.1f}%) | handoff step p10/50/90 {q(t_hand[H])} | at handoff: gear z {q(hand_state[H,0])} xy mm {q(hand_state[H,1])} tilt {q(hand_state[H,2])} | gear axis vs gripper axis deg {q(hand_state[H,3])}")
if a.bridge_steps: B = ~torch.isnan(bridge_state[:, 0]); print(f"RESULT bridge {a.bridge_steps} steps done {int(B.sum())}: gear z {q(bridge_state[B,0])} xy mm {q(bridge_state[B,1])} tilt {q(bridge_state[B,2])}")
print(f"RESULT released (auto) {int(R.sum())} (of handed off {R[H].float().mean()*100 if H.any() else 0:.1f}%) | steps handoff->release p10/50/90 {q((t_rel-t_hand)[R])}")
print(f"RESULT seated (xy<2mm, z<0.31, tilt<10, any step) {int(seated_any.sum())} = {seated_any.float().mean()*100:.1f}% of all, {seated_any[H].float().mean()*100 if H.any() else 0:.1f}% of handed off | inserted streak {ins_any.float().mean()*100:.1f}%")
print(f"RESULT term: timeout {(term==1).float().mean()*100:.1f}% drop {(term==2).float().mean()*100:.1f}% blowup {(term==3).float().mean()*100:.1f}% | drops among handed off {((term==2)&H).sum().item()} | among not handed off {((term==2)&~H).sum().item()}")
nh = H & ~R
if nh.any(): print(f"RESULT handed off, never released n {int(nh.sum())}: end z {q(end_state[nh,0])} xy mm {q(end_state[nh,1])} tilt {q(end_state[nh,2])}")
if (~H).any(): print(f"RESULT not handed off n {int((~H).sum())}: end z {q(end_state[~H,0])} xy mm {q(end_state[~H,1])}")
B = ~torch.isnan(bridge_state[:, 0]); ah = hand_state[:, 3]
trk = torch.tensor(np.degrees(TRK), device=dev); limv = torch.tensor(LIM, device=dev)
for lo, hi in [(0, 15), (15, 30), (30, 181)]:
    mk = H & (ah >= lo) & (ah < hi); mb = mk & B
    if not mk.any(): continue
    ok = mb & bheld & (bridge_state[:, 2] < 10) & (bridge_state[:, 1] < 4) & ((bridge_state[:, 0] - a.bridge_z).abs() < 0.01)
    print(f"FEAS in-hand {lo}-{hi}: handed {int(mk.sum())} bridge done {int(mb.sum())} held {int((mb & bheld).sum())} | "
          f"end gear tilt p50/p90 {q(bridge_state[mb, 2])} xy mm {q(bridge_state[mb, 1])} z {q(bridge_state[mb, 0])} | in-hand after {q(bridge_state[mb, 3])} | "
          f"joint-limit hits {int((mk & limv).sum())} | track err deg p50/p90/max {q(trk[mk])} {float(trk[mk].max()):.1f} | "
          f"REACHED (held, tilt<10, xy<4mm, z+-1cm) {int(ok.sum())} | seated {int((mk & seated_any).sum())}")
if a.video and a.video_allrl:
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    KF = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
    _VS = 2 if os.environ.get("VIDEO_FULL") == "1" else 1  # 12-03 option VIDEO_FULL=1: text and positions x2 on 1280x720 tiles
    font = ImageFont.truetype(KF, 21 * _VS); fs = ImageFont.truetype(KF, 17 * _VS); fbig = ImageFont.truetype(KF, 24 * _VS)
    cand = list(a.show); Hn = (t_hand >= 0).cpu().numpy(); ihn = hand_state[:, 3].cpu().numpy(); stn = ro_state.cpu().numpy(); sen = seated_any.cpu().numpy()
    swn = (t_ro >= 0).cpu().numpy(); trn = term.cpu().numpy()
    is_fail = lambda i: bool(Hn[i] and swn[i] and ihn[i] >= 30 and stn[i, 2] <= 12 and stn[i, 1] > 20 and not sen[i] and trn[i] != 2)
    S_ = [i for i in cand if sen[i]]; F_ = [i for i in cand if is_fail(i)]
    pick = ([S_[0]] if S_ else []) + ([F_[0]] if F_ else [])
    for i in S_[1:] + F_[1:] + cand:
        if len(pick) >= 4: break
        if i not in pick: pick.append(i)
    if os.environ.get("VIDEO_FIXED_ORDER") == "1": pick = cand[:4]  # 12-03: same tile = same env (side-by-side videos)
    VG = int(os.environ.get("VIDEO_GRID", "0"))  # 12-03 option: all --show envs in order on a VG-column grid; 'nan°' -> '–'
    if VG: pick = list(cand)
    why = {}
    for i in pick:
        if sen[i]: why[i] = ("성공: 축에 삽입", (120, 255, 120))
        elif is_fail(i): why[i] = (f"실패: {ihn[i]:.0f}° 쥠 → 세움(기울기 {stn[i, 2]:.0f}°), 축에서 {stn[i, 1]:.0f} mm 떨어져 넘김", (255, 140, 120))
        elif trn[i] == 2: why[i] = ("실패: 떨어뜨림", (255, 140, 120))
        elif not Hn[i]: why[i] = ("실패: 축 근처까지 못 옮김", (255, 140, 120))
        else: why[i] = ("실패: 삽입 못 함", (255, 140, 120))
    if VG: why = {k: (v[0].replace("nan°", "–"), v[1]) for k, v in why.items()}
    print("VIDEO candidates", cand, "| seated", S_, "| far-handover failures", F_, "| picked", pick, flush=True)
    wr = imageio.get_writer(a.video, fps=int(round(50 / a.video_every)), quality=8)
    for t, tiles, g2, tl2, ph2, bs2, la2, he2, se2, al2, fj2, rp2 in FR:
        ims = []
        for i in pick:
            fr = tiles[cand.index(i)]
            im = Image.fromarray(fr); d = ImageDraw.Draw(im); xy_ = np.linalg.norm(g2[i, :2] - PEG_np) * 1000
            st = "에피소드 종료" if not al2[i] else ("[1] 집기+carry [RL]" if ph2[i] == 0 else ("[2] 세우기 [RL]" if rp2[i] == 0 else ("[3] 삽입 [RL] - 자동 놓기" if la2[i] else "[3] 삽입 [RL]")))
            col = (120, 255, 120) if se2[i] else (255, 255, 255)
            d.text((10 * _VS, 6 * _VS), st + ("   >> 삽입 성공" if se2[i] else ""), fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            d.text((10 * _VS, 34 * _VS), f"env {i}  축까지 {xy_:.0f} mm  기울기 {tl2[i]:.0f}°  높이 {g2[i, 2]:.3f} m", fill=(230, 230, 230), font=fs, stroke_width=2, stroke_fill=(0, 0, 0))
            d.text((10 * _VS, 330 * _VS), why[i][0], fill=why[i][1], font=fs, stroke_width=2, stroke_fill=(0, 0, 0))
            ims.append(np.asarray(im))
        if VG:
            while len(ims) % VG: ims.append(np.zeros_like(ims[0]))
            full = Image.fromarray(np.concatenate([np.concatenate(ims[r:r + VG], 1) for r in range(0, len(ims), VG)], 0))
        else:
            while len(ims) < 4: ims.append(np.zeros_like(ims[0]))
            full = Image.fromarray(np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:4], 1)], 0))
        bar = Image.new("RGB", (full.width, 40 * _VS), (20, 20, 20)); db = ImageDraw.Draw(bar)
        db.text((10 * _VS, 7 * _VS), f"{a.label}   |   {t * 0.02:5.2f} s", fill=(255, 230, 80), font=fbig)
        out = Image.new("RGB", (full.width, full.height + 40 * _VS)); out.paste(bar, (0, 0)); out.paste(full, (0, 40 * _VS))
        wr.append_data(np.asarray(out))
    wr.close(); print("VIDEO", a.video, len(FR), "frames, envs", pick)
    if os.environ.get("VIDEO_FULL") == "1":  # 12-03 option: per-frame step / alive / seated of the shown envs (success-pair videos)
        import json as _js; _js.dump({str(i): [[int(f[0]), bool(f[9][i]), bool(f[8][i])] for f in FR] for i in pick}, open(a.video + ".frames.json", "w"))
elif a.video:
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22); fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    except Exception: font = fb = ImageFont.load_default()
    wr = imageio.get_writer(a.video, fps=50, quality=8)
    for t, tiles, g2, tl2, ph2, bs2, la2, he2, se2, al2, fj2, *_ in FR:
        ims = []
        for i, fr in zip(a.show, tiles):
            im = Image.fromarray(fr); d = ImageDraw.Draw(im); xy_ = np.linalg.norm(g2[i, :2] - PEG_np) * 1000
            st = "ENDED" if not al2[i] else ("carry policy" if ph2[i] == 0 else ("bridge" if bs2[i] < a.bridge_steps else ("RELEASED" if la2[i] else "scripted insert")))
            col = (120, 255, 120) if se2[i] else (255, 255, 255)
            d.text((10, 8), f"env {i}  {st}" + ("  SEATED" if se2[i] else "") + ("  held" if he2[i] else ""), fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            d.text((10, 36), f"gear z {g2[i, 2]:.3f}  to peg {xy_:.0f} mm  tilt {tl2[i]:.0f}  finger {fj2[i]:.2f}", fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            ims.append(np.asarray(im))
        while len(ims) < 4: ims.append(np.zeros_like(ims[0]))
        full = Image.fromarray(np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:4], 1)], 0)); d = ImageDraw.Draw(full)
        d.text((10, 694), f"{a.label}   step {t} ({t * 0.02:.2f} s)", fill=(255, 255, 0), font=fb, stroke_width=2, stroke_fill=(0, 0, 0))
        wr.append_data(np.asarray(full))
    wr.close(); print("VIDEO", a.video, len(FR), "frames")
if REC is not None:
    torch.save({k: torch.cat([r[k] for r in REC]) for k in REC[0]} | dict(seed=a.seed, carry=a.carry, task=TASK, joint_names=list(names), peg_xy=PEG.cpu()) if REC else {}, os.environ["RECORD_HANDOFF"])
    print("RECORDED", sum(len(r["env"]) for r in REC), "hand-off states ->", os.environ["RECORD_HANDOFF"], flush=True)
if RECB is not None:
    torch.save({k: torch.cat([r[k] for r in RECB]) for k in RECB[0]} | dict(seed=a.seed, carry=a.carry, task=TASK, joint_names=list(names), peg_xy=PEG.cpu(), bridge_z=a.bridge_z, bridge_steps=a.bridge_steps) if RECB else {}, os.environ["RECORD_BRIDGE"])
    print("RECORDED", sum(len(r["env"]) for r in RECB), "bridge-end states ->", os.environ["RECORD_BRIDGE"], flush=True)
if a.after == "reorient_rl":
    RS = t_ro >= 0
    print(f"REORIENT handed off {int(H.sum())} | switched {int(RS.sum())} | success {int(ro_succ.sum())} ({ro_succ[H].float().mean()*100 if H.any() else 0:.1f}% of handed off) | steps to switch {q((t_ro - t_hand)[RS])} | "
          f"at switch (success) z {q(ro_state[ro_succ, 0])} xy mm {q(ro_state[ro_succ, 1])} tilt {q(ro_state[ro_succ, 2])} | seated after success {int((seated_any & ro_succ).sum())} / after budget {int((seated_any & RS & ~ro_succ).sum())}", flush=True)
    print(f"REORIENT switch mode {a.ro_switch} (scales {a.score_scales}, plateau_k {a.plateau_k}) | restored {n_restored} | at switch (all) z {q(ro_state[RS, 0])} xy mm {q(ro_state[RS, 1])} "
          f"tilt {q(ro_state[RS, 2])} | best score {q(ro_best[RS & (ro_best < 1e8)])} at ro step {q(ro_best_t[RS & (ro_best < 1e8)])} | best state tilt {q(ro_best_state[RS & (ro_best < 1e8), 2])} xy mm {q(ro_best_state[RS & (ro_best < 1e8), 1])} z {q(ro_best_state[RS & (ro_best < 1e8), 0])}", flush=True)
if RECS is not None:
    torch.save({k: torch.cat([r[k] for r in RECS]) for k in RECS[0]} | dict(seed=a.seed, reorient=a.reorient, joint_names=list(names), peg_xy=PEG.cpu()) if RECS else {}, os.environ["RECORD_SWITCH"])
    print("RECORDED", sum(len(r["env"]) for r in RECS), "switch states ->", os.environ["RECORD_SWITCH"], flush=True)
if a.out: torch.save(dict(ro_succ=ro_succ.cpu(), t_ro=t_ro.cpu(), ro_state=ro_state.cpu(), ro_best=ro_best.cpu(), ro_best_t=ro_best_t.cpu(), ro_best_state=ro_best_state.cpu(), ro_switch=a.ro_switch, mon=MON.dump(), no_ceil=NO_CEIL, gear=GEAR, task=TASK, seed=a.seed, lift_ever=lift_ever.cpu(), phys_ever=phys_ever.cpu(), env_g_ever=env_g_ever.cpu(), t_loss=t_loss.cpu(), loss_pos=loss_pos.cpu(), loss_phase=loss_phase.cpu(), drop_pos=drop_pos.cpu(), inhand_lift=inhand_lift.cpu(), bridge=bridge_state.cpu(), bheld=bheld.cpu(), trk=trk.cpu(), lim=limv.cpu(), t_hand=t_hand.cpu(), t_rel=t_rel.cpu(), hand=hand_state.cpu(), rel=rel_state.cpu(), end=end_state.cpu(), seated=seated_any.cpu(), term=term.cpu(), pregrasp=(dict(h=PRE_H, steps=PRE_S, ee_err_mm=PRE_ERR, gear_moved_mm=PRE_GMOVE) if PRE_H > 0 else None)), a.out)
sys.stdout.flush(); os._exit(0)
