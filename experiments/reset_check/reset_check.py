"""Reset carry-over check (11-28, test only; env / code unchanged unless --fix names a test-time fix).

Runs a final policy continuously for --episodes episode lengths, as in training: envs auto-reset when they terminate or
time out. For every episode start it records the state 1, 3 and 10 steps after the reset:
  - all gripper joint positions / velocities,
  - each gripper body's position in the wrist_3 frame (mm),
  - gear: in-hand angle and gear-EE distance (held starts), or tilt / speed (floor starts),
and the state of the env on the last step of the previous episode (finger joint vs its target, gear in hand, in-hand
angle) to classify "jammed" ends. Episode 0 of every env starts from the freshly created scene and is the reference.

Episode outcome (per episode, before any termination):
  low-start (held) tasks: seated at the last step before the time-out (xy < 2 mm of the axle, root z < 0.310, tilt < 10 deg),
  CarryFix tasks: lifted grasp (gear root z > 0.25 within 5 cm of the EE for >= 10 steps) and reach (lifted and within 3 cm
  xy of the axle) at any step.
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("SHELF_PLACE_LOWSTART_BAND_FRAC", "0")
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--task", required=True); p.add_argument("--ckpt", required=True)
p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--episodes", type=float, default=3.0); p.add_argument("--out", required=True)
p.add_argument("--probe", action="store_true"); p.add_argument("--stochastic", action="store_true")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True
app = AppLauncher(a).app
import numpy as np, torch, gymnasium as gym  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa

cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.rewards.action_rate.weight = -0.005
HELD = hasattr(cfg.events, "reset_held_low")
if HELD: cfg.events.reset_held_low.params["band_frac"] = 0.0
env = gym.make(a.task, cfg=cfg); e = env.unwrapped; dev = e.device; N = e.num_envs; T = int(e.max_episode_length)
robot, obj, eef, O = e.scene["robot"], e.scene["object"], e.scene["ee_frame"], e.scene.env_origins
grip = e.action_manager.get_term("gripper_action")
peg_xy = getattr(cfg.actions.gripper_action, "peg_xy", None)
if peg_xy is None:
    peg_xy = (0.0, 0.62)
PEG = torch.tensor(peg_xy, device=dev, dtype=torch.float32)
jn = robot.joint_names; bn = robot.body_names
ARM = [i for i, n in enumerate(jn) if n in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")]
GJ = [i for i in range(len(jn)) if i not in ARM]; FJ = jn.index("finger_joint")
W3 = bn.index("wrist_3_link")
GB = [i for i, n in enumerate(bn) if any(k in n for k in ("finger", "knuckle", "robotiq", "gripper", "pad"))]
print("TASK", a.task, "HELD", HELD, "N", N, "T", T, "| joints", jn, "| gripper bodies", [bn[i] for i in GB], flush=True)

if a.probe:
    from pxr import Usd, UsdPhysics
    import omni.usd
    st = omni.usd.get_context().get_stage(); root = st.GetPrimAtPath("/World/envs/env_0/Robot")
    for pr in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if pr.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(pr)
            print("USDJOINT", pr.GetTypeName(), pr.GetName(), "excludeFromArticulation", j.GetExcludeFromArticulationAttr().Get(),
                  [str(x).split("/")[-1] for x in j.GetBody0Rel().GetTargets()], [str(x).split("/")[-1] for x in j.GetBody1Rel().GetTargets()],
                  "schemas", list(pr.GetAppliedSchemas()), flush=True)
    print("ARTICULATION joints", robot.num_joints, "bodies", robot.num_bodies, "fixed tendons", getattr(robot, "num_fixed_tendons", "?"), flush=True)
    print("default joint pos", dict(zip(jn, [round(float(v), 4) for v in robot.data.default_joint_pos[0]])), flush=True)

sd = torch.load(a.ckpt, map_location=dev, weights_only=False)["actor_state_dict"]
Ws = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith("weight")})
layers = []
for i, li in enumerate(Ws):
    w = sd[f"mlp.{li}.weight"]; layers.append(torch.nn.Linear(w.shape[1], w.shape[0]))
    if i < len(Ws) - 1: layers.append(torch.nn.ELU())
actor = torch.nn.Sequential(*layers).to(dev)
actor.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})  # same layout as rsl_rl (Linear at 0, 2, 4, 6)
actor.eval(); std = torch.exp(sd["distribution.std_param"]) if "distribution.std_param" in sd else None


def qinv_rot(q, v):  # rotate v by the inverse of q (wxyz)
    w, x, y, z = q.unbind(-1); u = torch.stack([-x, -y, -z], -1)
    t = 2 * torch.cross(u, v, dim=-1); return v + w[..., None] * t + torch.cross(u, t, dim=-1)
def zax(q):
    w, x, y, z = q.unbind(-1); return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
def tilt_deg(q): return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def inhand(): return torch.rad2deg(torch.acos((zax(obj.data.root_quat_w) * zax(eef.data.target_quat_w[:, 0, :])).sum(-1).abs().clamp(max=1)))
def link_off():  # (N, B, 3) gripper body positions in the wrist_3 frame, mm
    pw = robot.data.body_pos_w; qw = robot.data.body_quat_w
    rel = pw[:, GB] - pw[:, W3:W3 + 1]
    return qinv_rot(qw[:, W3:W3 + 1].expand(-1, len(GB), -1), rel) * 1000.0


KS = (1, 3, 10)
rec = {k: dict(ep=[], env=[], gq=[], gv=[], lo=[], ih=[], gd=[], tl=[], gs=[]) for k in KS}
prev_end = dict(ep=[], env=[], fin=[], fin_tgt=[], held=[], ih=[], tl=[], gz=[], term=[])
outc = dict(ep=[], env=[], success=[], lifted=[], reach=[], term=[])
ep_idx = torch.zeros(N, dtype=torch.long, device=dev)
lift_streak = torch.zeros(N, dtype=torch.long, device=dev); lifted = torch.zeros(N, dtype=torch.bool, device=dev); reach = lifted.clone()
seat_last = lifted.clone()
torch.manual_seed(a.seed)
obs, _ = env.reset(); o = obs["policy"]
S = int(a.episodes * T); t0 = time.time()
with torch.inference_mode():
    for step in range(S):
        # state of the last step of the current episode (read before the step that may reset it)
        g = obj.data.root_pos_w - O; Ee = eef.data.target_pos_w[:, 0, :] - O
        held_now = ((g - Ee).norm(dim=1) < 0.05) & (g[:, 2] > (0.25 if not HELD else 0.31))
        last = dict(fin=robot.data.joint_pos[:, FJ].clone(), fin_tgt=robot.data.joint_pos_target[:, FJ].clone(), held=held_now.clone(),
                    ih=inhand(), tl=tilt_deg(obj.data.root_quat_w), gz=g[:, 2].clone())
        act = actor(o)
        if a.stochastic and std is not None: act = act + std * torch.randn_like(act)
        obs, rew, ter, tru, ext = env.step(act); o = obs["policy"]
        done = ter | tru
        # episode outcome bookkeeping (state after the step; for done envs it is the post-reset state, so use 'last')
        g = obj.data.root_pos_w - O; Ee = eef.data.target_pos_w[:, 0, :] - O
        hl = ((g - Ee).norm(dim=1) < 0.05) & (g[:, 2] > 0.25) & ~done
        lift_streak = torch.where(hl, lift_streak + 1, torch.zeros_like(lift_streak)); lifted |= lift_streak >= 10
        reach |= lifted & hl & ((g[:, :2] - PEG).norm(dim=1) < 0.03)
        xy = (g[:, :2] - PEG).norm(dim=1)
        seat_now = (xy < 0.002) & (g[:, 2] < 0.310) & (tilt_deg(obj.data.root_quat_w) < 10.0)
        if done.any():
            d = torch.nonzero(done)[:, 0]
            tm = e.termination_manager
            tk = torch.zeros(N, dtype=torch.long, device=dev)
            for kk, name in ((1, "time_out"), (2, "object_dropping"), (3, "robot_blowup")):
                if name in tm.active_terms: tk[tm.get_term(name)] = kk
            outc["ep"].append(ep_idx[d].cpu()); outc["env"].append(d.cpu()); outc["success"].append((seat_last & (tk == 1))[d].cpu())
            outc["lifted"].append(lifted[d].cpu()); outc["reach"].append(reach[d].cpu()); outc["term"].append(tk[d].cpu())
            for k_ in ("fin", "fin_tgt", "held", "ih", "tl", "gz"): prev_end[k_].append(last[k_][d].cpu())
            prev_end["ep"].append((ep_idx[d] + 1).cpu()); prev_end["env"].append(d.cpu()); prev_end["term"].append(tk[d].cpu())
            ep_idx[d] += 1; lifted[d] = False; reach[d] = False; lift_streak[d] = 0
        seat_last = torch.where(done, torch.zeros_like(seat_last), seat_now)
        # episode-start snapshots: k steps after the reset (episode_length_buf == k)
        elb = e.episode_length_buf
        for k in KS:
            m = (elb == k)
            if not m.any(): continue
            d = torch.nonzero(m)[:, 0]; R = rec[k]
            R["ep"].append(ep_idx[d].cpu()); R["env"].append(d.cpu())
            R["gq"].append(robot.data.joint_pos[d][:, GJ].cpu()); R["gv"].append(robot.data.joint_vel[d][:, GJ].abs().max(1).values.cpu())
            R["lo"].append(link_off()[d].cpu()); R["ih"].append(inhand()[d].cpu())
            R["gd"].append(((obj.data.root_pos_w - eef.data.target_pos_w[:, 0, :]).norm(dim=1) * 1000)[d].cpu())
            R["tl"].append(tilt_deg(obj.data.root_quat_w)[d].cpu()); R["gs"].append(obj.data.root_lin_vel_w[d].norm(dim=1).cpu())
        if step % 200 == 0: print("step", step, "/", S, "episodes started", int(ep_idx.sum()), round(time.time() - t0), "s", flush=True)

cat = lambda L: torch.cat(L) if L else torch.zeros(0)
out = dict(task=a.task, ckpt=a.ckpt, seed=a.seed, held=HELD, T=T, gj=[jn[i] for i in GJ], gb=[bn[i] for i in GB],
           rec={k: {kk: cat(v) for kk, v in R.items()} for k, R in rec.items()}, prev_end={k: cat(v) for k, v in prev_end.items()},
           outcome={k: cat(v) for k, v in outc.items()})
torch.save(out, a.out)
print("SAVED", a.out, "episodes recorded", len(out["outcome"]["ep"]), flush=True)
sys.stdout.flush(); os._exit(0)
