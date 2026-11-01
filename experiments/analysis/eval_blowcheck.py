# generated from eval_gaplog.py + blow-up termination log (BLOG=<out.pt>): checks that robot_blowup resets exploded envs
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---------------- injected by make_eval.py ----------------
# 2026-10-29 (reward v2.1): the "held" checks call the task's own reward functions
# (mdp.rewards._gear_grasped / _gear_grasp_now), so eval and reward always judge a grasp the same way.
# The hook runs right after env.step; the reward manager already evaluated _gear_grasped this step, so
# the call returns that same cached mask. Envs that just reset are skipped (`live`).
import os as _os

_TARGET_EPISODES = int(_os.environ.get("EVAL_EPISODES", "100"))
_LIFT_Z = 0.245  # = lifting_object minimal_height in _apply_reward_v2
_SUSTAIN = int(_os.environ.get("EVAL_SUSTAIN", "10"))
_SHORT_LIFT = 10  # a lift run shorter than this counts as a knock/bounce
_OUT = _os.environ.get("EVAL_OUT", "")
_DUMP = _os.environ.get("EVAL_DUMP", "")
_DUMP_COLS = ["gz", "fj", "fvel", "err", "dist", "vrel", "wrel", "obj_v", "obj_w", "ee_v", "reset", "ep_len",
              "innerL", "innerR", "innerL_tgt", "innerR_tgt", "relx", "rely", "relz"]
_EE_OFFSET = (0.0, 0.0, 0.13)  # ee_frame offset in wrist_3_link
_ST = {"init": False}
# per-episode flags: name -> (description)
_FLAGS = {
    "lifted": f"gear lifted above {_LIFT_Z}",
    "now": "lifted & grasp condition true for one step (v2.1 single step, no streak)",
    "rew": "lifting reward fired (v2.1: lifted grasp held for a streak) = what the reward pays",
    "sus": f"lifting reward fired for >= {_SUSTAIN} consecutive steps",
    "v2": "OLD v2 lifting check fired (|fvel|<2, dist<0.07, single step) - for comparison",
    "v2sus": f"OLD v2 lifting check fired for >= {_SUSTAIN} consecutive steps",
}


def _eval_hook(env):
    import torch
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from shelf_retrieval.tasks.manager_based.shelf_retrieval.mdp.rewards import _gear_grasp_now, _gear_grasped

    e = getattr(env, "unwrapped", env)
    robot, obj, ee = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
    n, dev = e.num_envs, e.device
    if not _ST["init"]:
        _ST.update(init=True, fid=robot.find_joints(["finger_joint"])[0][0],
                   bid=robot.find_bodies("wrist_3_link")[0][0],
                   inner=robot.find_joints(["left_inner_finger_joint", "right_inner_finger_joint"])[0],
                   cfgs=(SceneEntityCfg("robot", joint_names=["finger_joint"]), SceneEntityCfg("object"),
                         SceneEntityCfg("ee_frame")),
                   flags={k: torch.zeros(n, dtype=torch.bool, device=dev) for k in _FLAGS},
                   counts={k: 0 for k in _FLAGS},
                   run_sus=torch.zeros(n, dtype=torch.long, device=dev),
                   run_v2=torch.zeros(n, dtype=torch.long, device=dev),
                   lift_run=torch.zeros(n, dtype=torch.long, device=dev),
                   paid_in_run=torch.zeros(n, device=dev),
                   paid_short=0.0, paid_total=0.0,
                   done=0, sum_maxz=0.0, maxz=torch.zeros(n, device=dev),
                   prev_len=e.episode_length_buf.clone(), rows=[])
        for c in _ST["cfgs"]:
            c.resolve(e.scene)
        return
    st, fl = _ST, _ST["flags"]
    cur = e.episode_length_buf
    reset = cur < st["prev_len"]
    st["prev_len"] = cur.clone()
    live = ~reset
    gz = obj.data.root_pos_w[:, 2]
    lifted = gz > _LIFT_Z

    # close lift runs that ended (gear came down, or episode reset) -> classify their paid reward
    ended = (st["lift_run"] > 0) & (~lifted | reset)
    short = ended & (st["lift_run"] < _SHORT_LIFT)
    st["paid_short"] += float(st["paid_in_run"][short].sum())
    st["paid_in_run"][ended] = 0.0
    st["lift_run"][ended] = 0

    if reset.any():
        for k in _FLAGS:
            st["counts"][k] += int(fl[k][reset].sum())
            fl[k][reset] = False
        st["sum_maxz"] += float(st["maxz"][reset].sum())
        st["done"] += int(reset.sum())
        st["maxz"][reset] = 0.0
        st["run_sus"][reset] = 0
        st["run_v2"][reset] = 0

    fcfg, ocfg, ecfg = st["cfgs"]
    now = _gear_grasp_now(e, fcfg, ocfg, ecfg) & lifted
    rew = _gear_grasped(e, fcfg, ocfg, ecfg, minimal_height=_LIFT_Z)  # same cached mask the reward used
    fj = robot.data.joint_pos[:, st["fid"]]
    fvel = robot.data.joint_vel[:, st["fid"]]
    dist = torch.norm(obj.data.root_pos_w - ee.data.target_pos_w[:, 0], dim=1)
    v2 = lifted & (fj > 0.30) & (fj < 0.70) & (fvel.abs() < 2.0) & (dist < 0.07)

    st["run_sus"] = torch.where(rew & live, st["run_sus"] + 1, torch.zeros_like(st["run_sus"]))
    st["run_v2"] = torch.where(v2 & live, st["run_v2"] + 1, torch.zeros_like(st["run_v2"]))
    for k, m in (("lifted", lifted), ("now", now), ("rew", rew), ("v2", v2),
                 ("sus", st["run_sus"] >= _SUSTAIN), ("v2sus", st["run_v2"] >= _SUSTAIN)):
        fl[k] |= m & live
    st["maxz"] = torch.where(live, torch.maximum(st["maxz"], gz), st["maxz"])
    st["lift_run"] += (lifted & live).long()
    paid = (rew & live).float()
    st["paid_in_run"] += paid
    st["paid_total"] += float(paid.sum())


    # --- blow-up termination check (experiments/analysis/eval_blowcheck.py) ---
    if "brows" not in st:
        st["brows"] = []
        st["rnames"] = list(e.reward_manager.active_terms)
    tm = e.termination_manager
    arm_ids = robot.find_joints(["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"], preserve_order=True)[0]
    arm = robot.data.joint_vel[:, arm_ids].abs().amax(1)  # after the reset of terminated envs
    st["brows"].append(torch.cat([torch.stack([tm.get_term("robot_blowup").float(), tm.get_term("object_dropping").float(),
        tm.get_term("time_out").float(), e.reward_buf.float(), arm.float(),
        (~torch.isfinite(robot.data.joint_pos).all(1)).float()], 1), e.reward_manager._step_reward.float()], 1).cpu())

    # --- gap analysis log (experiments/analysis/eval_gaplog.py) ---
    if "grows" not in st:
        st["grows"] = []
    from isaaclab.utils.math import euler_xyz_from_quat
    org = e.scene.env_origins
    gp = obj.data.root_pos_w - org
    _, _, gyaw = euler_xyz_from_quat(obj.data.root_quat_w)
    eep = ee.data.target_pos_w[:, 0] - org
    ftgt = robot.data.joint_pos_target[:, st["fid"]]
    st["grows"].append(torch.stack([gp[:, 0], gp[:, 1], gp[:, 2], gyaw, eep[:, 0], eep[:, 1], eep[:, 2], fj, fvel, ftgt,
        dist, now.float(), rew.float(), _gear_grasped(e, fcfg, ocfg, ecfg).float(), reset.float(), cur.float(),
        torch.norm(obj.data.root_lin_vel_w, dim=1), torch.norm(obj.data.root_ang_vel_w, dim=1)], 1).cpu().half())
    if _DUMP:
        bid, ij = st["bid"], st["inner"]
        w_b = robot.data.body_ang_vel_w[:, bid]
        r = quat_apply(robot.data.body_quat_w[:, bid], torch.tensor(_EE_OFFSET, device=dev).expand(n, 3))
        v_ee = robot.data.body_lin_vel_w[:, bid] + torch.cross(w_b, r, dim=1)
        rel = quat_apply_inverse(robot.data.body_quat_w[:, bid], obj.data.root_pos_w - ee.data.target_pos_w[:, 0])
        st["rows"].append(torch.cat([
            torch.stack([gz, fj, fvel, robot.data.joint_pos_target[:, st["fid"]] - fj, dist,
                         torch.norm(obj.data.root_lin_vel_w - v_ee, dim=1),
                         torch.norm(obj.data.root_ang_vel_w - w_b, dim=1),
                         torch.norm(obj.data.root_lin_vel_w, dim=1), torch.norm(obj.data.root_ang_vel_w, dim=1),
                         torch.norm(v_ee, dim=1), reset.float(), cur.float()], 1),
            robot.data.joint_pos[:, ij], robot.data.joint_pos_target[:, ij], rel], 1).cpu())

    if st["done"] >= _TARGET_EPISODES:
        N = st["done"]
        L = ["=" * 72, f"EVAL episodes: {N}   (grasp check = reward v2.1, from mdp.rewards)"]
        for k, desc in _FLAGS.items():
            L.append(f"EVAL {100 * st['counts'][k] / N:5.1f}%  ({st['counts'][k]:4d})  {desc}")
        share = 100 * st["paid_short"] / max(st["paid_total"], 1e-9)
        L.append(f"EVAL lifting-reward steps per episode               : {st['paid_total'] / N:.1f}")
        L.append(f"EVAL share of lifting reward paid on short lifts (<{_SHORT_LIFT} steps airborne): {share:.1f}%")
        L.append(f"EVAL mean max gear z per episode                    : {st['sum_maxz'] / N:.4f}")
        L.append("=" * 72)
        txt = "\n".join(L)
        print(txt, flush=True)
        if _OUT:
            open(_OUT, "w").write(txt + "\n")
        torch.save({"cols": ["gx","gy","gz","gyaw","ex","ey","ez","fj","fvel","ftgt","dist","now","rew","grasp","reset","ep_len","gv","gw"],
                    "data": torch.stack(st["grows"]), "step_dt": e.step_dt}, _os.environ["GLOG"])
        torch.save({"cols": ["blowup", "dropping", "time_out", "reward", "arm_vmax_after", "nonfinite"],
                    "rnames": st["rnames"], "data": torch.stack(st["brows"])}, _os.environ["BLOG"])
        if _DUMP:
            torch.save({"cols": _DUMP_COLS, "data": torch.stack(st["rows"]), "step_dt": e.step_dt}, _DUMP)
        _os._exit(0)
# ------------------------------------------------------------


"""Check for installed RSL-RL version."""

import importlib.metadata as metadata

from packaging import version

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import shelf_retrieval.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # export the trained policy to JIT and ONNX formats
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if version.parse(installed_version) >= version.parse("4.0.0"):
        # use the new export functions for rsl-rl >= 4.0.0
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
    else:
        # extract the neural network for rsl-rl < 4.0.0
        if version.parse(installed_version) >= version.parse("2.3.0"):
            policy_nn = runner.alg.policy
        else:
            policy_nn = runner.alg.actor_critic

        # extract the normalizer
        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        elif hasattr(policy_nn, "student_obs_normalizer"):
            normalizer = policy_nn.student_obs_normalizer
        else:
            normalizer = None

        # export to JIT and ONNX
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            _eval_hook(env)
            # reset recurrent states for episodes that have terminated
            if version.parse(installed_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            else:
                policy_nn.reset(dones)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
