"""Case-c evaluation (11-26): a Place-LowStart-Small-3Axle-V0 policy with the large and medium gears already seated on
their axles (free rigid bodies, as scripted_insert_3axle.py --seated large medium: centred assets, 26 g / 12 g, root
(axle x, 0.62, 0.3002)). Deterministic policy, one episode per env (first episode only), normal starts (band 0 by
SHELF_PLACE_LOWSTART_BAND_FRAC=0). Without --seated it is the same rollout with no neighbours (control).
Per env: inserted (place_inserted streak at any step), drop / blowup / timeout, and per neighbour: moved (> 2 mm xy from
its axle, root z > 0.305 or tilt > 5 deg) while the target was still held / after its release, still seated at the end
(xy <= 2 mm, z <= 0.310, tilt <= 10)."""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser(); p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0")
p.add_argument("--num_envs", type=int, default=256); p.add_argument("--seed", type=int, default=42)
p.add_argument("--seated", nargs="*", default=["large", "medium"])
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
ASSETS = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
AXW = {"large": -0.0555, "medium": 0.0, "small": 0.0355}; MASS = {"large": 0.026, "medium": 0.012}
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.rewards.action_rate.weight = -0.005
for k in a.seated:
    sp = cfg.scene.object.spawn.replace(usd_path=ASSETS + f"factory_gear_{k}_centered.usd",
                                        mass_props=cfg.scene.object.spawn.mass_props.replace(mass=MASS[k]))
    setattr(cfg.scene, f"seated_{k}", cfg.scene.object.replace(
        prim_path="{ENV_REGEX_NS}/Seated_" + k, spawn=sp,
        init_state=cfg.scene.object.init_state.replace(pos=(AXW[k], 0.62, 0.3002), rot=(1.0, 0.0, 0.0, 0.0),
                                                       lin_vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0))))
print("SEATED", a.seated, "| task", a.task, "| band_frac", cfg.events.reset_held_low.params.get("band_frac"))
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a); agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.checkpoint)
pol = runner.get_inference_policy(device="cuda:0")
N, T = e.num_envs, int(e.max_episode_length); dev = e.device; o = e.scene.env_origins
SE = {k: e.scene[f"seated_{k}"] for k in a.seated}


def tilt(q):
    return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))


def nb_state(k):
    ob = SE[k]; pp = ob.data.root_pos_w - o
    xy = torch.norm(pp[:, :2] - torch.tensor([AXW[k], 0.62], device=dev), dim=1)
    return xy, pp[:, 2], tilt(ob.data.root_quat_w)


alive = torch.ones(N, dtype=torch.bool, device=dev); ins = torch.zeros(N, dtype=torch.bool, device=dev)
term = torch.zeros(N, dtype=torch.long, device=dev); held_prev = torch.zeros(N, dtype=torch.bool, device=dev)
released = torch.zeros(N, dtype=torch.bool, device=dev)
mv_held = {k: torch.zeros(N, dtype=torch.bool, device=dev) for k in SE}; mv_after = {k: torch.zeros(N, dtype=torch.bool, device=dev) for k in SE}
end_ok = {k: torch.zeros(N, dtype=torch.bool, device=dev) for k in SE}; last_ok = {k: torch.ones(N, dtype=torch.bool, device=dev) for k in SE}
if SE:
    print("neighbours at start", {k: [round(float(v.max()), 4) for v in nb_state(k)] for k in SE})
obs = env.get_observations()
with torch.inference_mode():
    for t in range(T):
        obs, _, dones, _ = env.step(pol(obs))
        d = dones.bool()
        held = e._grasp_streaks["grasp"]["mask"]
        im = e._grasp_streaks.get("place_inserted", {"mask": torch.zeros_like(held)})["mask"]
        ins |= im & alive & ~d
        released |= alive & ~d & held_prev & ~held
        for k in SE:
            xy, z, tl = nb_state(k)
            mv = (xy > 0.002) | (z > 0.305) | (tl > 5.0)
            live = alive & ~d  # at a done step the neighbours are already reset
            mv_held[k] |= live & mv & ~released; mv_after[k] |= live & mv & released
            ok = (xy <= 0.002) & (z <= 0.310) & (tl <= 10.0)
            last_ok[k] = torch.where(live, ok, last_ok[k])
        nd = d & alive
        if nd.any():
            tm = e.termination_manager
            term[nd & tm.get_term("time_out")] = 1; term[nd & tm.get_term("object_dropping")] = 2; term[nd & tm.get_term("robot_blowup")] = 3
            for k in SE:
                end_ok[k] |= nd & last_ok[k]
        alive &= ~nd; held_prev = held.clone()
        if not alive.any():
            break
    for k in SE:
        end_ok[k] |= alive & last_ok[k]
f = lambda m: f"{100 * m.float().mean():5.1f}% ({int(m.sum())})"
print(f"RESULT {os.path.basename(a.checkpoint)} seed {a.seed} N {N} seated_neighbours {a.seated} | inserted {f(ins)} | "
      f"drop {f(term == 2)} blowup {f(term == 3)} timeout {f(term == 1)}")
anyt = torch.zeros(N, dtype=torch.bool, device=dev); allok = torch.ones(N, dtype=torch.bool, device=dev)
for k in SE:
    touched = mv_held[k] | mv_after[k]; anyt |= touched; allok &= end_ok[k]
    print(f"NEIGHBOUR {k}: moved {f(touched)} (while target held {f(mv_held[k])}, after release {f(mv_after[k])}) | "
          f"still seated at end {f(end_ok[k])}")
if SE:
    print(f"RESULT any neighbour moved {f(anyt)} | target inserted AND all neighbours seated at end {f(ins & allok)} | "
          f"inserted among envs with a neighbour moved {int((ins & anyt).sum())}/{int(anyt.sum())}")
sys.stdout.flush(); os._exit(0)
