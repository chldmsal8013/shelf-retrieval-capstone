"""GRASP-PREGRASP COPY (11-30) of shelf_diag/pipeline_shelf.py: proxy end-to-end for the short grasp policy (before the cuRobo link).
Env Grasp-FromPregrasp-Large-V0 (pre-grasp start as in training) with its success / push / tip terminations removed (time-out only),
episode --episode_s. Stages: (0) grasp policy (--carry: Grasp-FromPregrasp checkpoint; CarryFix3 model_8800 also loads, same 44 obs)
until the env's success (held, lifted 5 cm, 10 steps) -> (3) scripted TRANSIT, the stand-in for the cuRobo move: DLS IK keeping the
gripper orientation, EE straight up to z TRANSIT_Z then straight out of shelf 1 to (TRANSIT_X, 0), <= TRANSIT_V m/step -> (1) the
pipeline's scripted bridge (unchanged: joint-space move to the low-start pose over --joint_steps, then IK gear-vertical to the peg)
-> scripted insertion with the auto-release rule (unchanged). The rest of the original file is unchanged.
Original docstring:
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
p.add_argument("--after", choices=["policy", "scripted", "handoff", "bridge_rl"], default="scripted"); p.add_argument("--fk_dir", default=os.path.dirname(os.path.abspath(__file__)))
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True
# 11-28 --after handoff: all-RL chain. At the hand-off the InsertFromHandoff policy (--insert, 46 inputs) takes over at once (no
# bridge), arm target = hand-off joints + HANDOFF_ARM_SCALE * action (as Place-InsertFromHandoff-Large-V0), same auto release.
if a.after == "handoff": a.bridge_steps = 0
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
TASK = os.environ.get("TASK", "Isaac-ShelfRetrieval-Grasp-FromPregrasp-Large-V0")  # CarryFix tasks: gear set by the env, use GEAR=keep
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed; cfg.episode_length_s = a.episode_s
cfg.terminations.gp_success = None; cfg.terminations.gp_pushed = None; cfg.terminations.gp_tipped = None
TRANSIT_Z = float(os.environ.get("TRANSIT_Z", "0.45")); TRANSIT_X = float(os.environ.get("TRANSIT_X", "0.45")); TRANSIT_V = float(os.environ.get("TRANSIT_V", "0.004"))
TRANSIT_MAX = int(os.environ.get("TRANSIT_MAX", "150"))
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
print("BASE3AX", bool(os.environ.get("BASE3AX")), flush=True)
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
latched = torch.zeros(N, dtype=torch.bool, device=dev); t_rel = torch.full((N,), -1, device=dev)
last_raw = torch.zeros(N, NOUT, device=dev)
alive = torch.ones(N, dtype=torch.bool, device=dev); seated_any = torch.zeros(N, dtype=torch.bool, device=dev)
ins_any = seated_any.clone(); term = torch.zeros(N, dtype=torch.long, device=dev)
hand_state = torch.full((N, 4), float("nan"), device=dev); bridge_state = torch.full((N, 4), float("nan"), device=dev); rel_state = hand_state.clone(); end_state = hand_state.clone()
xy_after = {}; obs = env.get_observations()
FJ = robot.find_joints("finger_joint")[0][0]
env_g_ever = torch.zeros(N, dtype=torch.bool, device=dev); phys_streak = torch.zeros(N, dtype=torch.long, device=dev); phys_ever = env_g_ever.clone()
near_ever = env_g_ever.clone(); near3_phys = env_g_ever.clone(); fin_held = []; gz_max = torch.zeros(N, device=dev); first_lift_t = torch.full((N,), -1, device=dev)
FR = []
QT = np.zeros((N, 6)); RT = np.zeros((N, 3, 3)); WPA = np.zeros((N, 3)); tdone_a = np.zeros(N, bool); tend = np.zeros(N, bool)
ttr = torch.zeros(N, dtype=torch.long, device=dev); t_succ_p = torch.full((N,), -1, device=dev); inhand_succ = torch.full((N,), float('nan'), device=dev)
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
        # grasp success -> transit (stage 3); transit done -> the original hand-off to the bridge
        news = alive & (phase == 0) & e._gp["succ_ever"]
        if news.any():
            phase[news] = 3; t_succ_p[news] = t; ttr[news] = 0; inhand_succ[news] = inhand_deg()[news]
            qm_ = robot.data.joint_pos[:, arm_ids].cpu().numpy()
            for i in torch.nonzero(news).flatten().tolist():
                QT[i] = qm_[i].copy(); _p, _R = fk_ee(QT[i]); RT[i] = _R; WPA[i] = np.array([_p[0], _p[1], TRANSIT_Z])
        m3 = alive & (phase == 3)
        if m3.any():
            for i in torch.nonzero(m3).flatten().tolist():
                pc_, _ = fk_ee(QT[i]); wp = WPA[i] if (np.linalg.norm(pc_ - WPA[i]) > 0.003 and not tdone_a[i]) else np.array([TRANSIT_X, 0.0, TRANSIT_Z])
                if np.linalg.norm(pc_ - WPA[i]) <= 0.003: tdone_a[i] = True
                dv = wp - pc_; n_ = np.linalg.norm(dv)
                if n_ > TRANSIT_V: dv *= TRANSIT_V / n_
                QT[i] = ik_full(QT[i], pc_ + dv, RT[i])
                if tdone_a[i] and np.linalg.norm(fk_ee(QT[i])[0] - np.array([TRANSIT_X, 0.0, TRANSIT_Z])) < 0.003: tend[i] = True
            ttr[m3] += 1
            act[m3, :6] = ((torch.tensor(QT, device=dev, dtype=torch.float32) - q0p_arm) / arm_scale)[m3]; act[m3, 6] = 1.0
        tdone = m3 & (torch.tensor(tend, device=dev) | (ttr >= TRANSIT_MAX)) & (ttr >= 10)
        newh = tdone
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
        elif m.any() and a.after == "bridge_rl":
            # V1 layout (45): joint_pos_rel 0-11, joint_vel 12-23, gear position 24-26, target 27-33, last arm action 34-39,
            # gear offset to the peg 40-41, gear axis 42-44 (the carry env's obs 41-43)
            oi = torch.cat([o[:, :34], last_raw, torch.clamp((g[:, :2] - PEG) * 100.0, -5.0, 5.0), o[:, 41:44]], 1).clone()
            oi[:, 0:12] = robot.data.joint_pos - q0_low
            raw = ins(oi)
            a_arm = (off_bridge + 0.1 * raw[:, :6] - q0p_arm) / arm_scale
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
        if a.video:
            vc = e.viewport_camera_controller; tiles = []
            for i in a.show:
                vc.set_view_env_index(i); vc.update_view_location(eye=a.eye, lookat=a.lookat); e.sim.render(); e.sim.render()
                tiles.append(np.asarray(_Im.fromarray(e.render()).resize((640, 360))))
            g2 = (obj.data.root_pos_w - O); FR.append((t, tiles, g2.cpu().numpy(), tilt_deg(obj.data.root_quat_w).cpu().numpy(), phase.cpu().numpy().copy(),
                       bstep.cpu().numpy().copy(), latched.cpu().numpy().copy(), held.cpu().numpy().copy(), seated_any.cpu().numpy().copy(), alive.cpu().numpy().copy(), robot.data.joint_pos[:, FJ].cpu().numpy().copy()))
        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - PEG, dim=1); tl = tilt_deg(obj.data.root_quat_w)
        d = dones.bool()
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
GS = t_succ_p >= 0
print(f"RESULT grasp success {int(GS.sum())} ({GS.float().mean()*100:.1f}%) step p10/50/90 {q(t_succ_p[GS])} in-hand at success {q(inhand_succ[GS])} | transit done (= handed to bridge) {int((t_hand >= 0).sum())} transit steps p50 {q((t_hand - t_succ_p)[(t_hand >= 0)])}")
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
if a.video:
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22); fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    except Exception: font = fb = ImageFont.load_default()
    wr = imageio.get_writer(a.video, fps=50, quality=8)
    for t, tiles, g2, tl2, ph2, bs2, la2, he2, se2, al2, fj2 in FR:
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
if a.out: torch.save(dict(t_succ=t_succ_p.cpu(), inhand_succ=inhand_succ.cpu(), mon=MON.dump(), no_ceil=NO_CEIL, gear=GEAR, task=TASK, seed=a.seed, lift_ever=lift_ever.cpu(), phys_ever=phys_ever.cpu(), env_g_ever=env_g_ever.cpu(), t_loss=t_loss.cpu(), loss_pos=loss_pos.cpu(), loss_phase=loss_phase.cpu(), drop_pos=drop_pos.cpu(), inhand_lift=inhand_lift.cpu(), bridge=bridge_state.cpu(), bheld=bheld.cpu(), trk=trk.cpu(), lim=limv.cpu(), t_hand=t_hand.cpu(), t_rel=t_rel.cpu(), hand=hand_state.cpu(), rel=rel_state.cpu(), end=end_state.cpu(), seated=seated_any.cpu(), term=term.cpu(), pregrasp=(dict(h=PRE_H, steps=PRE_S, ee_err_mm=PRE_ERR, gear_moved_mm=PRE_GMOVE) if PRE_H > 0 else None)), a.out)
sys.stdout.flush(); os._exit(0)
