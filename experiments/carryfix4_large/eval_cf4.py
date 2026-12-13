"""Eval for CarryFix4-Large (11-30). Env Place-CarryFix4-Large-V0 with the push termination OFF (and no curriculum): the policy's own
behaviour is measured the same way for model_8800 and CarryFix4 checkpoints (44 obs / 7 actions, same task as CarryFix3). Home start,
12 s, deterministic policy, first episode per env. Quantities from mdp/carryfix4.py: lift moment (held = grasp mask + gear within 5 cm
of the EE, root >= 2 cm up), in-hand angle at the lift, pre-lift horizontal push (largest gear displacement from its spawn point
before the lift), hand-off (persistent grasp mask + gear within 3 cm xy of the peg) and the in-hand angle there, drop (lost after the
lift, before the hand-off, 10 steps).
usage: python eval_cf4.py --ckpt model.pt --seed 42 [--out x.json] [--npz x.npz]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--out", default=None); p.add_argument("--npz", default=None)
p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-CarryFix4-Large-V0")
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
cfg.rewards.action_rate.weight = -0.005; cfg.terminations.cf4_pushed = None; cfg.curriculum = None
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.ckpt)
pol = runner.get_inference_policy(device="cuda:0")
N, dev = e.num_envs, e.device; B = e._cf4
obs = env.get_observations(); alive = torch.ones(N, dtype=torch.bool, device=dev)
K = ("lifted", "t_lift", "inhand_lift", "maxdisp", "handoff", "inhand_handoff", "t_handoff", "drop")
R = {k: torch.zeros(N, device=dev) for k in K + ("term_drop", "blowup")}
with torch.inference_mode():
    for t in range(int(e.max_episode_length) + 1):
        obs, _, dones, _ = env.step(pol(obs)); d = dones.bool(); nd = d & alive
        if nd.any():
            for k in K: R[k][nd] = B["last"][k][nd].float()
            tm = e.termination_manager
            R["term_drop"][nd] = tm.get_term("object_dropping")[nd].float(); R["blowup"][nd] = tm.get_term("robot_blowup")[nd].float()
        alive &= ~d
        if not alive.any(): break
L = R["lifted"].bool(); H = R["handoff"].bool(); ih = R["inhand_lift"]; ihh = R["inhand_handoff"]
qs = lambda x: [round(v, 1) for v in torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()] if x.numel() else None
pc = lambda m: round(m.float().mean().item() * 100, 2)
bins = lambda x: {f"{lo}-{hi}": pc((x >= lo) & (x < hi)) for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181))} if x.numel() else None
r = dict(ckpt=a.ckpt, seed=a.seed, n=N, lifted=pc(L), handoff=pc(H), handoff_of_lifted=pc(H[L]) if L.any() else None,
         push_mm_lifted_p10_50_90=qs(R["maxdisp"][L] * 1000), push_mm_all_p10_50_90=qs(R["maxdisp"] * 1000),
         push_le30mm_of_lifted=pc(R["maxdisp"][L] <= 0.03) if L.any() else None, push_le100mm_of_lifted=pc(R["maxdisp"][L] <= 0.10) if L.any() else None,
         inhand_lift_p10_50_90=qs(ih[L]), inhand_lift_le15_of_lifted=pc(ih[L] <= 15) if L.any() else None, inhand_lift_bins_of_lifted=bins(ih[L]),
         inhand_handoff_p10_50_90=qs(ihh[H]), inhand_handoff_bins_of_handoff=bins(ihh[H]), drop=pc(R["drop"].bool()),
         drop_of_lifted=pc(R["drop"].bool()[L]) if L.any() else None, term_drop=pc(R["term_drop"].bool()), blowup=pc(R["blowup"].bool()),
         lift_step_p50=qs(R["t_lift"][L]), handoff_step_p10_50_90=qs(R["t_handoff"][H]))
print("EVAL", json.dumps(r), flush=True)
if a.out: json.dump(r, open(a.out, "w"), indent=1)
if a.npz: np.savez(a.npz, **{k: v.cpu().numpy() for k, v in R.items()})
sys.stdout.flush(); os._exit(0)
