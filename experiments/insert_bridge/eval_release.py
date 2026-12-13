"""BRIDGE COPY (11-29) of insert_handoff/eval_release.py for Place-InsertFromBridge-Large-V0: start states = bridge-end states
(SHELF_BRIDGE_STATES, default insert_bridge/record/test.pt); bins = in-hand angle at the carry hand-off of the recorded episode
(merge_bridge.py stores it as inhand; the bridge-end angle is inhand_bridge), the same bins as the pipeline comparison. Otherwise unchanged:
In-env eval of an InsertFromHandoff policy with release diagnostics (11-29). Same protocol as eval_insert.py: held-out
hand-off states (SHELF_HANDOFF_STATES, default record/test.pt), deterministic policy, first episode per env, seated =
xy < 2 mm, z < 0.31, tilt < 10 deg at any step. On top of eval_insert.py:
- release step (episode step = steps after hand-off) and the gear state on the step the latch decided (the state the
  action term saw): xy to the axle, root z, tilt, gear linear / angular speed;
- drops split into before release (gripper still closed) and after release;
- grace check: max finger joint position change (opening) and max finger target below grace_target during the grace steps.
Works for V0 (7-dim action) and V1 (6-dim, auto-release gripper term). Prints "EVAL {json}" and writes --out json, plus
per-env arrays to --npz if given.
usage: python eval_release.py --ckpt model.pt --seed 42 [--task ...-V0|-V1] [--out x.json] [--npz x.npz]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--out", default=None); p.add_argument("--npz", default=None)
p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-InsertFromBridge-Large-V0")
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
cfg.events.reset_bridge.params["states_file"] = os.environ.get("SHELF_BRIDGE_STATES", os.path.expanduser("~/shelf_retrieval/experiments/insert_bridge/record/test.pt"))
cfg.rewards.action_rate.weight = -0.005
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.ckpt)
pol = runner.get_inference_policy(device="cuda:0")
obj = e.scene["object"]; robot = e.scene["robot"]; O = e.scene.env_origins; N = e.num_envs; dev = e.device
grip = e.action_manager.get_term("gripper_action"); gc = grip.cfg
AX = torch.tensor(gc.peg_xy, device=dev); fid = grip._joint_ids
def tilt_deg(q): return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def state():
    g = obj.data.root_pos_w - O
    return torch.stack([torch.norm(g[:, :2] - AX, dim=1) * 1e3, g[:, 2], tilt_deg(obj.data.root_quat_w),
                        torch.norm(obj.data.root_lin_vel_w, dim=1), torch.norm(obj.data.root_ang_vel_w, dim=1)], 1)
obs = env.get_observations()
inh = e._episode_start_inhand.clone()
alive = torch.ones(N, dtype=torch.bool, device=dev); seated = torch.zeros_like(alive); term = torch.zeros(N, dtype=torch.long, device=dev)
released = torch.zeros_like(alive); t_rel = torch.full((N,), -1, dtype=torch.long, device=dev); t_end = torch.full((N,), -1, dtype=torch.long, device=dev)
rel_state = torch.full((N, 5), float("nan"), device=dev); drop_before = torch.zeros_like(alive)
f0 = robot.data.joint_pos[:, fid].clone().view(N, -1)[:, 0]
grace_open = torch.zeros(N, device=dev); grace_tgt_low = torch.zeros(N, device=dev)
with torch.inference_mode():
    for t in range(int(e.max_episode_length) + 1):
        s_pre = state()  # the state the action term sees on this step
        obs, _, dones, _ = env.step(pol(obs))
        g = obj.data.root_pos_w - O; xy = torch.norm(g[:, :2] - AX, dim=1); d = dones.bool()
        seated |= alive & ~d & (xy < 0.002) & (g[:, 2] < 0.31) & (tilt_deg(obj.data.root_quat_w) < 10.0)
        lt = grip._latched.bool()
        # a latch on this step (done envs were reset, so read the latch only for envs that did not finish)
        new = alive & ~released & lt & ~d
        if new.any():
            t_rel[new] = t; rel_state[new] = s_pre[new]
        released |= new
        if t < gc.latch_grace_steps:
            f = robot.data.joint_pos[:, fid].view(N, -1)[:, 0]
            grace_open = torch.where(alive & ~d, torch.maximum(grace_open, (f0 - f)), grace_open)  # finger joint: larger = more closed
            tg = grip._processed_actions[:, 0]
            grace_tgt_low = torch.where(alive & ~d, torch.maximum(grace_tgt_low, gc.grace_target - tg), grace_tgt_low)
        nd = d & alive
        if nd.any():
            tm = e.termination_manager
            term[nd & tm.get_term("object_dropping")] = 2; term[nd & tm.get_term("robot_blowup")] = 3; term[nd & tm.get_term("time_out")] = 1
            t_end[nd] = t
            drop_before |= nd & tm.get_term("object_dropping") & ~released
        alive &= ~d
        if not alive.any(): break
pc = lambda m: (m.float().mean().item() * 100)
def q(x):
    x = x[~torch.isnan(x)] if x.dtype.is_floating_point else x
    return [round(v, 3) for v in torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9], device=x.device)).tolist()] if x.numel() else None
R = released
res = dict(ckpt=a.ckpt, task=a.task, seed=a.seed, N=N, seated=pc(seated), released=pc(R),
           drop=pc(term == 2), drop_before_release=int(drop_before.sum()), drop_after_release=int(((term == 2) & ~drop_before).sum()),
           blowup=pc(term == 3), timeout=pc(term == 1), seated_given_released=(pc(seated[R]) if R.any() else None),
           seated_without_release=int((seated & ~R).sum()),
           release_step=q(t_rel[R].float()),
           rel_seated=dict(n=int((R & seated).sum()), xy_mm=q(rel_state[R & seated, 0]), z=q(rel_state[R & seated, 1]), tilt=q(rel_state[R & seated, 2]),
                           lin_speed=q(rel_state[R & seated, 3]), ang_speed=q(rel_state[R & seated, 4])),
           rel_failed=dict(n=int((R & ~seated).sum()), xy_mm=q(rel_state[R & ~seated, 0]), z=q(rel_state[R & ~seated, 1]), tilt=q(rel_state[R & ~seated, 2]),
                           lin_speed=q(rel_state[R & ~seated, 3]), ang_speed=q(rel_state[R & ~seated, 4])),
           grace=dict(steps=int(gc.latch_grace_steps), max_finger_open_rad=float(grace_open.max()), max_target_below_closed=float(grace_tgt_low.max()),
                      released_before_grace=int((R & (t_rel < gc.latch_grace_steps)).sum())),
           bins={})
for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181)):
    m = (inh >= lo) & (inh < hi)
    res["bins"][f"{lo}-{hi}"] = dict(n=int(m.sum()), seated=pc(seated[m]) if m.any() else float("nan"), released=pc(R[m]) if m.any() else float("nan"),
                                     drops=int((m & (term == 2)).sum()), release_step_p50=(q(t_rel[m & R].float()) or [None] * 3)[1])
print("EVAL " + json.dumps(res), flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)
if a.npz:
    np.savez(a.npz, inh=inh.cpu().numpy(), seated=seated.cpu().numpy(), released=R.cpu().numpy(), t_rel=t_rel.cpu().numpy(), t_end=t_end.cpu().numpy(),
             term=term.cpu().numpy(), rel_state=rel_state.cpu().numpy(), drop_before=drop_before.cpu().numpy())
sys.stdout.flush(); os._exit(0)
