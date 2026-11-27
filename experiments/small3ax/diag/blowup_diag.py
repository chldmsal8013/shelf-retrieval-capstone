"""Blow-up diagnosis (11-26): roll a Small-3Axle checkpoint with the STOCHASTIC policy (as in training), 256 envs, 600
steps (envs reset as in training), band starts as in training. At every robot_blowup termination print the state one step
before (at the done step the env is already reset): gear position vs the small axle, tilt, held, gripper latched, finger,
EE (wrist_3) z, fastest arm joint and its speed, and the same one step earlier for the joint speeds."""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser(); p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-LowStart-Small-3Axle-V0")
p.add_argument("--num_envs", type=int, default=256); p.add_argument("--seed", type=int, default=42); p.add_argument("--steps", type=int, default=600)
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
cfg.rewards.action_rate.weight = -0.005
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a); agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.checkpoint)
pol = runner.get_inference_policy(device="cuda:0")
N = e.num_envs; o = e.scene.env_origins; robot = e.scene["robot"]; obj = e.scene["object"]
AX = torch.tensor(cfg.actions.gripper_action.peg_xy, device=e.device)
arm = robot.find_joints(["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"], preserve_order=True)[0]
fj = robot.find_joints("finger_joint")[0][0]; w3 = robot.find_bodies("wrist_3_link")[0][0]
gt = e.action_manager.get_term("gripper_action")
names = ["pan", "lift", "elbow", "w1", "w2", "w3"]


def snap():
    g = obj.data.root_pos_w - o; q = obj.data.root_quat_w
    return dict(xy=torch.norm(g[:, :2] - AX, dim=1) * 1000, z=g[:, 2].clone(),
                tilt=torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1))),
                held=e._grasp_streaks["grasp"]["mask"].clone(), lat=gt._latched.clone(), fin=robot.data.joint_pos[:, fj].clone(),
                eez=(robot.data.body_pos_w[:, w3, 2] - o[:, 2]).clone(), qd=robot.data.joint_vel[:, arm].clone(),
                t=e.episode_length_buf.clone())


ev = []; nb = 0; neps = 0
obs = env.get_observations(); obs, _, _, _ = env.step(pol(obs, stochastic_output=True)); prev = snap(); prev2 = prev
with torch.inference_mode():
    for t in range(a.steps):
        obs, _, dones, _ = env.step(pol(obs, stochastic_output=True))
        d = dones.bool(); bl = d & e.termination_manager.get_term("robot_blowup")
        neps += int(d.sum())
        for i in torch.nonzero(bl).flatten().tolist():
            nb += 1; s = prev; s2 = prev2; j = int(s["qd"][i].abs().argmax())
            ev.append(dict(xy=float(s["xy"][i]), z=float(s["z"][i]), tilt=float(s["tilt"][i]), held=bool(s["held"][i]), lat=bool(s["lat"][i]), t=int(s["t"][i])))
            if nb <= 25:
                print(f"BLOWUP t {t} env {i} ep_step {int(s['t'][i])} | gear xy {float(s['xy'][i]):.1f} mm z {float(s['z'][i]):.4f} tilt {float(s['tilt'][i]):.0f} "
                      f"held {bool(s['held'][i])} latched {bool(s['lat'][i])} finger {float(s['fin'][i]):.3f} | EE(w3) z {float(s['eez'][i]):.3f} | "
                      f"max |qd| prev {names[j]} {float(s['qd'][i, j]):.1f} rad/s (2 steps before {float(s2['qd'][i].abs().max()):.1f})", flush=True)
        prev2 = prev; prev = snap()
print(f"SUMMARY {os.path.basename(a.checkpoint)} stochastic {a.steps} steps x {N} envs: episodes ended {neps}, blowups {nb}")
if ev:
    z = np.array([x["z"] for x in ev]); xy = np.array([x["xy"] for x in ev]); held = np.array([x["held"] for x in ev]); lat = np.array([x["lat"] for x in ev])
    tl = np.array([x["tilt"] for x in ev]); ts = np.array([x["t"] for x in ev])
    print(f"SUMMARY at blowup (step before): held {held.mean():.2f} latched {lat.mean():.2f} | gear z p10/50/90 {np.percentile(z, [10, 50, 90]).round(4)} "
          f"| xy p10/50/90 {np.percentile(xy, [10, 50, 90]).round(1)} mm | tilt p50 {np.median(tl):.0f} | gear on axle (xy<4mm, z<0.345) {((xy < 4) & (z < 0.345)).mean():.2f} "
          f"| ep step p10/50/90 {np.percentile(ts, [10, 50, 90]).round(0)}")
sys.stdout.flush(); os._exit(0)
