"""In-env eval of an InsertFromHandoff policy (11-28): Place-InsertFromHandoff-Large-V0 reset from held-out hand-off states
(SHELF_HANDOFF_STATES, default record/test.pt), deterministic policy (actor mean), one episode per env (the first episode
after env creation, so no reset carry-over), seated = gear root within 2 mm (xy) of the axle, z < 0.31, tilt < 10 deg at
any step (as pipeline_shelf.py). Reports seated / released / drop / blowup / timeout overall and per in-hand angle bin of
the start state (<=15, 15-30, 30-60, 60+ deg). usage: python eval_insert.py --ckpt model.pt --seed 42 [--num_envs 256] [--out x.json]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--out", default=None); p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-InsertFromHandoff-Large-V0")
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
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.events.reset_handoff.params["states_file"] = os.environ.get("SHELF_HANDOFF_STATES", os.path.expanduser("~/shelf_retrieval/experiments/insert_handoff/record/test.pt"))
cfg.rewards.action_rate.weight = -0.005
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.ckpt)
pol = runner.get_inference_policy(device="cuda:0")
obj = e.scene["object"]; O = e.scene.env_origins; N = e.num_envs; dev = e.device
AX = torch.tensor(cfg.actions.gripper_action.peg_xy, device=dev)
def tilt_deg(q): return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
obs = env.get_observations()
inh = e._episode_start_inhand.clone()  # start state of the first episode
alive = torch.ones(N, dtype=torch.bool, device=dev); seated = torch.zeros_like(alive); term = torch.zeros(N, dtype=torch.long, device=dev)
grip = e.action_manager.get_term("gripper_action"); released = torch.zeros_like(alive)
with torch.inference_mode():
    for t in range(int(e.max_episode_length) + 1):
        obs, _, dones, _ = env.step(pol(obs))
        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - AX, dim=1); d = dones.bool()
        seated |= alive & ~d & (xy < 0.002) & (g[:, 2] < 0.31) & (tilt_deg(obj.data.root_quat_w) < 10.0)
        lt = getattr(grip, "_latched", None)
        if lt is not None: released |= alive & ~d & lt.bool()
        nd = d & alive
        if nd.any():
            tm = e.termination_manager
            term[nd & tm.get_term("object_dropping")] = 2; term[nd & tm.get_term("robot_blowup")] = 3; term[nd & tm.get_term("time_out")] = 1
        alive &= ~d
        if not alive.any(): break
res = dict(ckpt=a.ckpt, seed=a.seed, N=N, seated=seated.float().mean().item() * 100, released=released.float().mean().item() * 100,
           drop=(term == 2).float().mean().item() * 100, blowup=(term == 3).float().mean().item() * 100, timeout=(term == 1).float().mean().item() * 100, bins={})
for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181)):
    m = (inh >= lo) & (inh < hi)
    res["bins"][f"{lo}-{hi}"] = dict(n=int(m.sum()), seated=(seated[m].float().mean().item() * 100) if m.any() else float("nan"))
print("EVAL " + json.dumps(res), flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)
sys.stdout.flush(); os._exit(0)
