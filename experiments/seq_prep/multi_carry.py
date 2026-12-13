"""12-02 sequential-task readiness, steps 1-2: one gear's CarryFix policy on the shelf-1 floor with the other gears lying next to it.

No env / config / model change: the CarryFix env cfg is built as usual and edited here only (extra gear objects, a reset event that
places every gear at this run's start pose). Scene / base as pipe_reorient.py with BASE3AX=1, BASE3AX_AXLE=<gear> (the carried gear's
axle at the carry target (0, 0.62)). One episode per env (12 s, 600 steps), carry policy only.

  --gear large|medium|small         the gear being picked (its CarryFix policy, the policy's "object")
  --layout A|B|C                    start xy of all three gears (LAYOUTS below), yaw U(-15, 15) deg, xy jitter U(-5, 5) mm per env
  --others large,medium|...|none    gears also on the floor (default: none = solo)
  --init_from prev.pt               chained run: start poses of this gear and the others = the poses at the end of the previous stage
                                    (same env index, same num_envs), e.g. medium after the large stage

Per env (saved with --out): lifted (pipe_reorient rule), handed off (env grasp mask, gear within 3 cm xy of the axle), pre-lift push,
and for each other gear its pose at the start and at the freeze step (hand-off of the carried gear; else the end of the episode or
termination). After the hand-off the arm is at shelf 2 in the real chain, so the other gears no longer change."""
import argparse, copy, math, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--gear", choices=["large", "medium", "small"], required=True)
p.add_argument("--layout", default="A"); p.add_argument("--others", default="none"); p.add_argument("--init_from", default=None)
p.add_argument("--num_envs", type=int, default=64); p.add_argument("--seed", type=int, default=42); p.add_argument("--out", required=True)
p.add_argument("--jitter_mm", type=float, default=5.0); p.add_argument("--yaw_deg", type=float, default=15.0)
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True; sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch  # noqa
from rsl_rl.runners import OnPolicyRunner  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from shelf_retrieval.tasks.manager_based.shelf_retrieval.config.ur5 import joint_pos_env_cfg as _jc  # noqa

LOGS = os.path.expanduser("~/shelf_retrieval/logs/rsl_rl/shelf_retrieval_ur5")
CARRY = {"large": ("Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0", f"{LOGS}/2026-11-28_16-59-28_carryfix3_large/model_8800.pt"),
         "medium": ("Isaac-ShelfRetrieval-Place-CarryFix-V0", f"{LOGS}/2026-11-27_01-35-39_carryfix_medium/model_4600.pt"),
         "small": ("Isaac-ShelfRetrieval-Place-CarryFix-Small-V0", f"{LOGS}/2026-11-27_10-26-51_carryfix_small/model_6500.pt")}
_A = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
GEARS = {"large": ("factory_gear_large_centered.usd", 0.026, 0.031), "medium": ("factory_gear_medium_centered.usd", 0.012, 0.0245),
         "small": ("factory_gear_small_centered.usd", 0.0049, 0.0109)}  # usd, mass kg, outer radius m
# All carry policies were trained with the gear at (0.75, 0) + U(+-3 cm) x, U(+-10 cm) y, yaw U(+-15 deg) (EventCfg.reset_object_position).
# Layout centres stay within that window minus the 5 mm jitter: x 0.725-0.775, y -0.095..0.095.
LAYOUTS = {
    "A": {"large": (0.75, -0.095), "medium": (0.75, 0.010), "small": (0.75, 0.095)},   # one row across, large on the -y side
    "B": {"large": (0.75, 0.095), "medium": (0.75, -0.010), "small": (0.75, -0.095)},  # A mirrored (large on the +y side)
    "C": {"large": (0.725, -0.080), "medium": (0.775, 0.005), "small": (0.725, 0.090)},  # zig-zag: large / small in front, medium at the back
}
OTHERS = [] if a.others in ("none", "") else a.others.split(",")
assert a.gear not in OTHERS
TASK, CK = CARRY[a.gear]
CK = os.environ.get("MC_CKPT", CK)  # 12-02: evaluate another checkpoint of the same carry env (e.g. the neighbour fine-tune)
print("CARRY CKPT", CK, flush=True)
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed; cfg.episode_length_s = 12.0
cfg.rewards.action_rate.weight = -0.005
# scene as pipe_reorient.py BASE3AX=1 BASE3AX_AXLE=<gear>
cfg.scene.peg.spawn.usd_path = os.path.abspath(_jc.PLACE_3AX_BASE_USD); cfg.scene.peg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
cfg.scene.peg.init_state.pos = (_jc.PLACE_3AX_BASE_POS[0] - _jc.PLACE_3AX_AXLE_XY[a.gear][0], _jc.PLACE_PEG_POS[1], _jc.PLACE_PEG_POS[2])
cfg.sim.physx.gpu_collision_stack_size = 2**29
Z0 = float(cfg.scene.object.init_state.pos[2])

# start poses (env frame): layout + jitter, or the previous stage's end poses
g_ = torch.Generator().manual_seed(1000 + a.seed)
def layout_pose(name):
    x, y = LAYOUTS[a.layout][name]; n = a.num_envs
    pos = torch.stack([torch.full((n,), x), torch.full((n,), y), torch.full((n,), Z0)], 1)
    pos[:, :2] += (torch.rand(n, 2, generator=g_) * 2 - 1) * a.jitter_mm * 1e-3
    yaw = (torch.rand(n, generator=g_) * 2 - 1) * math.radians(a.yaw_deg)
    return torch.cat([pos, torch.stack([torch.cos(yaw / 2), torch.zeros(n), torch.zeros(n), torch.sin(yaw / 2)], 1)], 1)
START = {nm: layout_pose(nm) for nm in ["large", "medium", "small"]}  # drawn for all three always, so solo / multi runs share the start poses
if a.init_from:
    prev = torch.load(a.init_from, weights_only=False); assert prev["num_envs"] == a.num_envs
    for nm, pose in prev["end_pose"].items(): START[nm] = pose.clone()
    print("init_from", a.init_from, "poses for", list(prev["end_pose"]), flush=True)

def set_pose(env, env_ids, asset_cfg, name):  # reset event: the run's start pose (env frame), zero velocity
    obj = env.scene[asset_cfg.name]; ids = env_ids.to(env.device)
    pose = START[name].to(env.device)[ids].clone(); pose[:, :3] += env.scene.env_origins[ids]
    obj.write_root_pose_to_sim(pose, env_ids=ids); obj.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), env_ids=ids)

cfg.events.reset_object_position = EventTermCfg(func=set_pose, mode="reset", params={"asset_cfg": SceneEntityCfg("object"), "name": a.gear})
for nm in OTHERS:
    oc = copy.deepcopy(cfg.scene.object); oc.prim_path = "{ENV_REGEX_NS}/Gear_" + nm
    oc.spawn.usd_path = _A + GEARS[nm][0]; oc.spawn.mass_props.mass = GEARS[nm][1]
    oc.init_state.pos = (*LAYOUTS[a.layout][nm], Z0)  # not on top of the carried gear before the first reset
    setattr(cfg.scene, "gear_" + nm, oc)
    setattr(cfg.events, "reset_gear_" + nm, EventTermCfg(func=set_pose, mode="reset", params={"asset_cfg": SceneEntityCfg("gear_" + nm), "name": nm}))
print(f"MULTI gear {a.gear} task {TASK} layout {a.layout} others {OTHERS or 'none'} seed {a.seed} envs {a.num_envs} init_from {a.init_from}", flush=True)

agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(CK)
carry = runner.get_inference_policy(device="cuda:0")
dev = e.device; N, T = e.num_envs, int(e.max_episode_length); O = e.scene.env_origins
obj = e.scene["object"]; eef = e.scene["ee_frame"]; PEG = torch.tensor([0.0, 0.62], device=dev)
OBJ = {nm: e.scene["gear_" + nm] for nm in OTHERS}

def tilt_deg(q):
    return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def pose_env(o):
    return torch.cat([o.data.root_pos_w - O, o.data.root_quat_w], 1)

alive = torch.ones(N, dtype=torch.bool, device=dev); frozen = torch.zeros(N, dtype=torch.bool, device=dev)
lift_streak = torch.zeros(N, dtype=torch.long, device=dev); lift_ever = torch.zeros(N, dtype=torch.bool, device=dev)
t_hand = torch.full((N,), -1, device=dev); t_lift = torch.full((N,), -1, device=dev); push = torch.full((N,), float("nan"), device=dev)
term = torch.zeros(N, dtype=torch.long, device=dev)
obs = env.get_observations()
start_obj = pose_env(obj).clone(); start_oth = {nm: pose_env(o).clone() for nm, o in OBJ.items()}
end_oth = {nm: v.clone() for nm, v in start_oth.items()}; max_disp = {nm: torch.zeros(N, device=dev) for nm in OTHERS}
max_tilt = {nm: torch.zeros(N, device=dev) for nm in OTHERS}; end_obj = start_obj.clone()
print("start check: carried gear xy mm vs requested p max", float(((start_obj[:, :2] - START[a.gear][:, :2].to(dev)).norm(dim=1) * 1e3).max()), flush=True)
with torch.inference_mode():
    for t in range(T):
        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - PEG, dim=1)
        held = getattr(e, "_grasp_streaks", {}).get("grasp", {"mask": torch.zeros(N, dtype=torch.bool, device=dev)})["mask"]
        eep = eef.data.target_pos_w[:, 0, :] - O; phys = (g[:, 2] > 0.215) & (torch.norm(g - eep, dim=1) < 0.05)
        lift_streak = torch.where(phys & alive & (g[:, 2] > 0.25), lift_streak + 1, torch.zeros_like(lift_streak))
        nl = (lift_streak >= 10) & alive & ~lift_ever
        push[nl] = (g[nl, :2] - start_obj[nl, :2]).norm(dim=1) * 1e3; t_lift[nl] = t; lift_ever |= nl
        upd = alive & ~frozen  # other gears' state, sampled before the step (a done env is reset inside env.step)
        for nm, o in OBJ.items():
            pe = pose_env(o); end_oth[nm][upd] = pe[upd]
            max_disp[nm] = torch.where(upd, torch.maximum(max_disp[nm], (pe[:, :2] - start_oth[nm][:, :2]).norm(dim=1)), max_disp[nm])
            max_tilt[nm] = torch.where(upd, torch.maximum(max_tilt[nm], tilt_deg(pe[:, 3:])), max_tilt[nm])
        end_obj[upd] = pose_env(obj)[upd]
        newh = alive & (t_hand < 0) & held & (xy < 0.03)
        t_hand[newh] = t; frozen |= newh
        obs, _, d, _ = env.step(carry(obs)); d = d.bool()
        nd = d & alive
        if nd.any():
            tm = e.termination_manager
            term[nd & tm.get_term("object_dropping")] = 2; term[nd & tm.get_term("time_out")] = 1
            if "robot_blowup" in tm.active_terms: term[nd & tm.get_term("robot_blowup")] = 3
        alive &= ~d
        if not alive.any(): break

H = t_hand >= 0
def pc(m): return f"{100.0 * float(m.float().mean()):.1f}"
print(f"RESULT gear {a.gear} layout {a.layout} others {OTHERS or 'none'} | lifted {pc(lift_ever)}% handed off {pc(H)}% | drop term {pc(term == 2)}% "
      f"| push p50 mm {float(push[lift_ever].median()) if lift_ever.any() else float('nan'):.0f}", flush=True)
res = dict(gear=a.gear, layout=a.layout, others=OTHERS, seed=a.seed, num_envs=N, init_from=a.init_from, lifted=lift_ever.cpu(), handed=H.cpu(),
           t_hand=t_hand.cpu(), t_lift=t_lift.cpu(), push_mm=push.cpu(), term=term.cpu(), start_obj=start_obj.cpu(), end_obj=end_obj.cpu(),
           start_oth={k: v.cpu() for k, v in start_oth.items()}, end_oth={k: v.cpu() for k, v in end_oth.items()},
           max_disp_mm={k: (v * 1e3).cpu() for k, v in max_disp.items()}, max_tilt={k: v.cpu() for k, v in max_tilt.items()},
           end_pose={k: v.cpu() for k, v in end_oth.items()})  # poses handed to the next stage (--init_from)
for nm in OTHERS:
    dsp = (end_oth[nm][:, :2] - start_oth[nm][:, :2]).norm(dim=1) * 1e3; tl = tilt_deg(end_oth[nm][:, 3:])
    print(f"OTHER {nm}: moved > 5 mm {pc(dsp > 5)}% | > 20 mm {pc(dsp > 20)}% | tipped (tilt > 30) {pc(tl > 30)}% | off floor (z < 0.18) {pc(end_oth[nm][:, 2] < 0.18)}% "
          f"| disp p50/p90 mm {float(dsp.median()):.0f}/{float(dsp.quantile(0.9)):.0f}", flush=True)
torch.save(res, a.out); print("saved", a.out, flush=True)
env.close(); app.close()
