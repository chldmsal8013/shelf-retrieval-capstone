"""Eval for Reorient-FromHandoff-Large-V0 (11-30). Start states: recorded model_8800 hand-off states (SHELF_HANDOFF_STATES,
default insert_handoff/record/test.pt, held out). Deterministic policy, first episode per env. The success termination is
switched off here so the state on the success step can be saved (success = first step the env's success flag is set:
target range at rest for 10 steps, mdp/reorient.py); drop / slip / time-out / blowup terminations as in training.
--policy: checkpoint (45 obs / 6 actions: Reorient or InsertFromHandoff V1 policies), or "zero" (action 0 = hold the hand-off
pose; to calibrate slip / drift).
Reports: success, success step, state at success (gear z, xy mm, tilt, in-hand, arm joint speed), closest approach for the
rest (min tilt, min distance to the target point), drop, slip (and the largest slip measures, for calibration), time-out,
blowup, success per in-hand angle bin of the hand-off state (0-15, 15-30, 30-60, 60+).
--save_states f.pt: the success states in the bridge-record format (q, qd, gear, gear_quat, gear_vel, ee, ee_quat, inhand =
hand-off in-hand angle, inhand_bridge = in-hand angle now, tilt, xy_mm, held, t), for insert_bridge/eval_release.py
(SHELF_BRIDGE_STATES=f.pt) = hand the success states to InsertFromBridge model_5700.
usage: python eval_reorient.py --policy <ckpt|zero> --seed 42 [--out x.json] [--save_states x.pt] [--npz x.npz]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--policy", required=True); p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--out", default=None); p.add_argument("--save_states", default=None); p.add_argument("--npz", default=None)
p.add_argument("--task", default="Isaac-ShelfRetrieval-Reorient-FromHandoff-Large-V0")
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True; sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch, numpy as np  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from shelf_retrieval.tasks.manager_based.shelf_retrieval.mdp import reorient as RO  # noqa
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.events.reset_handoff.params["states_file"] = os.environ.get("SHELF_HANDOFF_STATES", os.path.expanduser("~/shelf_retrieval/experiments/insert_handoff/record/test.pt"))
cfg.rewards.action_rate.weight = -0.005
cfg.terminations.ro_success = None
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
N, dev = e.num_envs, e.device
if a.policy != "zero":
    from rsl_rl.runners import OnPolicyRunner  # noqa
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
    agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.policy)
    pol = runner.get_inference_policy(device="cuda:0")
robot, obj, eef, O = e.scene["robot"], e.scene["object"], e.scene["ee_frame"], e.scene.env_origins
obs = env.get_observations()
inh0 = e._episode_start_inhand.clone()
alive = torch.ones(N, dtype=torch.bool, device=dev)
succ = torch.zeros(N, dtype=torch.bool, device=dev); t_succ = torch.full((N,), -1, device=dev); sst = torch.zeros(N, 6, device=dev)
term = torch.zeros(N, dtype=torch.long, device=dev)  # 1 timeout 2 drop 3 slip 4 blowup 5 floor
min_tilt = torch.zeros(N, device=dev); min_d = torch.zeros(N, device=dev); slip_m = torch.zeros(N, device=dev); slip_deg = torch.zeros(N, device=dev)
REC = []
with torch.inference_mode():
    for t in range(int(e.max_episode_length) + 1):
        act = pol(obs) if a.policy != "zero" else torch.zeros(N, e.action_manager.total_action_dim, device=dev)
        obs, _, dones, _ = env.step(act)
        d = dones.bool(); B = e._ro
        new = alive & ~d & B["succ"] & ~succ
        if new.any():
            succ |= new; t_succ[new] = t; sst[new] = B["succ_state"][new]
            g = obj.data.root_pos_w - O
            REC.append(dict(env=torch.nonzero(new).flatten().cpu(), t=torch.full((int(new.sum()),), t), q=robot.data.joint_pos[new].cpu(),
                            qd=robot.data.joint_vel[new].cpu(), gear=g[new].cpu(), gear_quat=obj.data.root_quat_w[new].cpu(),
                            gear_vel=obj.data.root_vel_w[new].cpu(), ee=(eef.data.target_pos_w[:, 0, :] - O)[new].cpu(),
                            ee_quat=eef.data.target_quat_w[:, 0, :][new].cpu(), inhand=inh0[new].cpu(), inhand_bridge=B["succ_state"][new, 3].cpu(),
                            tilt=B["succ_state"][new, 2].cpu(), xy_mm=B["succ_state"][new, 1].cpu(), held=torch.ones(int(new.sum()), dtype=torch.bool)))
        live = alive & ~d
        min_tilt[live] = B["min_tilt"][live]; min_d[live] = B["min_d"][live]; slip_m[live] = B["slip_m"][live]; slip_deg[live] = B["slip_deg"][live]
        nd = d & alive
        if nd.any():
            L = B["last"]; tm = e.termination_manager
            min_tilt[nd] = L["min_tilt"][nd]; min_d[nd] = L["min_d"][nd]; slip_m[nd] = L["slip_m"][nd]; slip_deg[nd] = L["slip_deg"][nd]
            for code, tn in ((1, "time_out"), (5, "object_dropping"), (2, "ro_dropped"), (3, "ro_slipped"), (4, "robot_blowup")):
                if tn in tm.active_terms: term[nd & tm.get_term(tn)] = code
        alive &= ~d
        if not alive.any(): break
qs = lambda x: [round(v, 2) for v in torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()] if x.numel() else None
pc = lambda m: round(m.float().mean().item() * 100, 2)
S = succ
r = dict(policy=a.policy, seed=a.seed, n=N, success=pc(S), success_step_p10_50_90=qs(t_succ[S]),
         at_success=dict(z=qs(sst[S, 0]), xy_mm=qs(sst[S, 1]), tilt=qs(sst[S, 2]), inhand=qs(sst[S, 3]), qd=qs(sst[S, 4])),
         fail_min_tilt=qs(min_tilt[~S]), fail_min_dist_mm=qs(min_d[~S] * 1000),
         drop=pc(term == 2), slip=pc(term == 3), floor_drop=pc(term == 5), blowup=pc(term == 4), timeout_no_success=pc((term == 1) & ~S),
         slip_mm_all=qs(slip_m * 1000), slip_deg_all=qs(slip_deg),
         slip_mm_p99=round(float(torch.quantile(slip_m, 0.99)) * 1000, 2), slip_deg_p99=round(float(torch.quantile(slip_deg, 0.99)), 2), bins={})
for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181)):
    m = (inh0 >= lo) & (inh0 < hi)
    r["bins"][f"{lo}-{hi}"] = dict(n=int(m.sum()), success=pc(S[m]) if m.any() else None, drop_slip=pc((term[m] == 2) | (term[m] == 3)) if m.any() else None)
print("EVAL", json.dumps(r), flush=True)
if a.out: json.dump(r, open(a.out, "w"), indent=1)
if a.save_states:
    names = robot.joint_names
    torch.save({k: torch.cat([x[k] for x in REC]) for k in REC[0]} | dict(seed=a.seed, policy=a.policy, joint_names=list(names)) if REC else {}, a.save_states)
    print("SAVED", sum(len(x["env"]) for x in REC), "success states ->", a.save_states, flush=True)
if a.npz:
    np.savez(a.npz, inh0=inh0.cpu().numpy(), succ=S.cpu().numpy(), t_succ=t_succ.cpu().numpy(), sst=sst.cpu().numpy(), term=term.cpu().numpy(),
             min_tilt=min_tilt.cpu().numpy(), min_d=min_d.cpu().numpy(), slip_m=slip_m.cpu().numpy(), slip_deg=slip_deg.cpu().numpy())
sys.stdout.flush(); os._exit(0)
