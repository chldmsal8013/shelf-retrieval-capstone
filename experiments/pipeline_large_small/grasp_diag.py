"""Floor-grasp phase diagnosis (11-26, test only): Place-V0 with the medium carry policy (model_4123), gear swapped by
GEAR=medium|large|small (centred USD + mass, as pipeline_gear.py). First --steps steps, 256 envs, deterministic.
Per env: step the fingers start closing (finger > 0.15), and at that step the gear tilt, the gear-centre offset from the
EE point (horizontal, and EE height above the gear root); tipped before lifted (tilt > 45 deg while gear root z < 0.23);
finger value once settled (median over steps with finger velocity ~0 after closing); lifted at the end (root z > 0.215 and
within 5 cm of the EE point)."""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser(); p.add_argument("--num_envs", type=int, default=256); p.add_argument("--seed", type=int, default=42)
p.add_argument("--steps", type=int, default=80)
p.add_argument("--carry", default=os.path.expanduser("~/locked_checkpoints/place_carry_holdorig_model_4123/model_4123.pt"))
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True; sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch, numpy as np  # noqa
from rsl_rl.runners import OnPolicyRunner  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
TASK = "Isaac-ShelfRetrieval-Place-V0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed; cfg.rewards.action_rate.weight = -0.005
_A = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
GEAR = os.environ.get("GEAR", "medium")
_G = {"medium": ("factory_gear_medium_centered.usd", 0.012), "large": ("factory_gear_large_centered.usd", 0.026), "small": ("factory_gear_small_centered.usd", 0.0049)}[GEAR]
cfg.scene.object.spawn.usd_path = _A + _G[0]; cfg.scene.object.spawn.mass_props.mass = _G[1]
agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a); agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.carry)
pol = runner.get_inference_policy(device="cuda:0")
N = e.num_envs; dev = e.device; O = e.scene.env_origins; robot = e.scene["robot"]; obj = e.scene["object"]; eef = e.scene["ee_frame"]
FJ = robot.find_joints("finger_joint")[0][0]


def tilt(q):
    return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))


g0 = obj.data.root_pos_w - O
t_close = torch.full((N,), -1, device=dev); c_tilt = torch.full((N,), float("nan"), device=dev); c_off = c_tilt.clone(); c_dz = c_tilt.clone()
tipped = torch.zeros(N, dtype=torch.bool, device=dev); alive = torch.ones(N, dtype=torch.bool, device=dev); fin_set = []
obs = env.get_observations(); fprev = robot.data.joint_pos[:, FJ].clone()
with torch.inference_mode():
    for t in range(a.steps):
        obs, _, dones, _ = env.step(pol(obs))
        alive &= ~dones.bool()
        g = obj.data.root_pos_w - O; tl = tilt(obj.data.root_quat_w); ee = eef.data.target_pos_w[:, 0, :] - O
        f = robot.data.joint_pos[:, FJ]
        new = alive & (t_close < 0) & (f > 0.15)
        t_close = torch.where(new, t, t_close); c_tilt = torch.where(new, tl, c_tilt)
        c_off = torch.where(new, torch.norm((g - ee)[:, :2], dim=1) * 1000, c_off); c_dz = torch.where(new, (ee[:, 2] - g[:, 2]) * 1000, c_dz)
        tipped |= alive & (tl > 45) & (g[:, 2] < 0.23)
        settled = alive & (t_close >= 0) & ((f - fprev).abs() < 0.002) & (f > 0.15)
        if settled.any(): fin_set.append(f[settled])
        fprev = f.clone()
    g = obj.data.root_pos_w - O; ee = eef.data.target_pos_w[:, 0, :] - O
    lifted = alive & (g[:, 2] > 0.215) & (torch.norm(g - ee, dim=1) < 0.05)
q = lambda x: np.round(np.nanpercentile(x.cpu().numpy(), [10, 50, 90]), 1).tolist()
C = t_close >= 0; fs = torch.cat(fin_set) if fin_set else torch.zeros(1, device=dev)
print(f"GRASP {GEAR} N {N} seed {a.seed} {a.steps} steps | gear at reset z {q(g0[:, 2] * 1000)} mm | fingers closed {C.float().mean() * 100:.1f}% at step {q(t_close[C].float())}")
print(f"GRASP {GEAR} at closing: gear tilt {q(c_tilt[C])} deg | gear-EE horizontal offset {q(c_off[C])} mm | EE above gear root {q(c_dz[C])} mm")
print(f"GRASP {GEAR} tipped (tilt > 45 deg, root z < 0.23) before step {a.steps}: {tipped.float().mean() * 100:.1f}% | settled finger p10/50/90 {q(fs)} | "
      f"lifted & in hand at step {a.steps}: {lifted.float().mean() * 100:.1f}% (of tipped {lifted[tipped].float().mean() * 100 if tipped.any() else 0:.1f}%, of not tipped {lifted[~tipped].float().mean() * 100 if (~tipped).any() else 0:.1f}%)")
sys.stdout.flush(); os._exit(0)
