"""Gripper chatter diagnosis (no PPO): same scripted motion in every env, different gripper settings per env.

Timeline (control steps, 50 Hz):
  0- 40  hover, gripper open                         (settle)
 40- 90  close IN AIR to the grasp command            (no contact)            window F = 60-90
 90-110  open
110-150  descend to grasp pose, open
150-200  close on the gear, arm still                 (gear on the floor)     window H = 175-200
200-240  lift back to hover
240-320  hold lifted                                  (gear in the air)       window L = 260-320

Per env: finger_joint damping x grasp command x arm-action noise x gripper-target noise x repeat.
Noise (white, per control step) starts at t=40 and imitates the trained policy's jittery actions:
  arm noise   = std added to the arm actions (action units; joint target = default + 0.5 * action)
  grip noise  = std added to the finger_joint target [rad]
Only finger_joint's drive matters: every other gripper joint is a PhysX mimic joint of finger_joint.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Gripper chatter diagnosis.")
parser.add_argument("--task", type=str, default="Isaac-ShelfRetrieval-Pregrasp-V2-UR5-v0")
parser.add_argument("--dampings", type=str, default="0.2,1.0,2.0,5.0")
parser.add_argument("--commands", type=str, default="0.56", help="finger_joint targets used to grasp")
parser.add_argument("--arm_noises", type=str, default="0")
parser.add_argument("--grip_noises", type=str, default="0")
parser.add_argument("--reps", type=int, default=1)
parser.add_argument("--gear_contact_offset", type=float, default=None)
parser.add_argument("--gear_rest_offset", type=float, default=None)
parser.add_argument("--dt", type=float, default=None, help="override sim dt (decimation adjusted to keep 50 Hz)")
parser.add_argument("--dump", type=str, default="")
parser.add_argument("--label", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import itertools  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import shelf_retrieval.tasks  # noqa: E402, F401

ARM_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
# absolute grasp pose from scripts/test_grasp_diag.py (home default + 0.5 * GRASP)
GRASP_ABS = [-0.146, -0.927, 0.9135, -1.5575, -1.571, 0.0]
T_END = 320
WIN = {"F": (60, 90), "H": (175, 200), "L": (260, 320)}
COLS = ["fj", "fvel", "ftgt", "gz", "relx", "rely", "relz", "eex", "eey", "eez", "ftorque"]


def fl(s):
    return [float(x) for x in s.split(",")]


def main():
    keys = list(itertools.product(fl(args_cli.dampings), fl(args_cli.commands), fl(args_cli.arm_noises),
                                  fl(args_cli.grip_noises)))
    variants = [k for k in keys for _ in range(args_cli.reps)]
    n = len(variants)

    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    cfg.episode_length_s = 20.0
    cfg.events.reset_object_position.params["pose_range"] = {}
    if args_cli.dt is not None:
        ratio = cfg.sim.dt / args_cli.dt
        cfg.sim.dt = args_cli.dt
        cfg.decimation = int(round(cfg.decimation * ratio))
        cfg.sim.render_interval = cfg.decimation
    cp = cfg.scene.object.spawn.collision_props
    if args_cli.gear_contact_offset is not None:
        cp.contact_offset = args_cli.gear_contact_offset
    if args_cli.gear_rest_offset is not None:
        cp.rest_offset = args_cli.gear_rest_offset
    env = gym.make(args_cli.task, cfg=cfg)
    env.reset()
    e = env.unwrapped
    dev = e.device
    robot, obj, ee = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
    arm_ids = robot.find_joints(ARM_NAMES, preserve_order=True)[0]
    fid = robot.find_joints(["finger_joint"])[0][0]
    default = robot.data.default_joint_pos[0, arm_ids]
    grasp_act = (torch.tensor(GRASP_ABS, device=dev) - default) / 0.5

    V = torch.tensor(variants, device=dev)  # n x 4: damping, command, arm noise, grip noise
    robot.write_joint_damping_to_sim(V[:, 0:1], joint_ids=[fid])
    cmd_act = (V[:, 1] - 0.4) / 0.4
    arm_sd, grip_sd = V[:, 2:3], V[:, 3] / 0.4  # grip noise converted to action units (scale 0.4)
    gen = torch.Generator(device=dev).manual_seed(0)

    rows = []
    for t in range(T_END):
        with torch.inference_mode():
            a = torch.zeros(env.action_space.shape, device=dev)
            if t < 110:
                k = 0.0
            elif t < 150:
                k = min(1.0, (t - 110) / 30)
            elif t < 200:
                k = 1.0
            elif t < 240:
                k = max(0.0, 1 - (t - 200) / 30)
            else:
                k = 0.0
            a[:, :6] = grasp_act * k
            closing = (40 <= t < 90) or (t >= 150)
            a[:, 6] = cmd_act if closing else -1.0
            if t >= 40:
                a[:, :6] += arm_sd * torch.randn(n, 6, device=dev, generator=gen)
                if closing:
                    a[:, 6] += grip_sd * torch.randn(n, device=dev, generator=gen)
            env.step(a)
            rel = obj.data.root_pos_w - ee.data.target_pos_w[:, 0]
            eep = ee.data.target_pos_w[:, 0]
            rows.append(torch.stack([
                robot.data.joint_pos[:, fid], robot.data.joint_vel[:, fid], robot.data.joint_pos_target[:, fid],
                obj.data.root_pos_w[:, 2], rel[:, 0], rel[:, 1], rel[:, 2], eep[:, 0], eep[:, 1], eep[:, 2],
                robot.data.applied_torque[:, fid],
            ], 1).cpu())
    D = torch.stack(rows)  # T, n, F
    c = {k: i for i, k in enumerate(COLS)}

    def per_env(i):
        out = {}
        for wn, (a0, a1) in WIN.items():
            fv = D[a0:a1, i, c["fvel"]]
            out[f"{wn}rms"], out[f"{wn}max"] = float(fv.pow(2).mean().sqrt()), float(fv.abs().max())
        f = D[40:90, i, c["fj"]]
        reach = (f >= 0.9 * f[-10:].mean()).nonzero()
        out["rise"] = int(reach[0]) if len(reach) else -1
        rel = D[WIN["L"][0]:WIN["L"][1], i, c["relx"]:c["relz"] + 1]
        out["jit"] = float((rel - rel.mean(0)).norm(dim=1).std() * 1000)
        eep = D[WIN["L"][0]:WIN["L"][1], i, c["eex"]:c["eez"] + 1]
        out["eespd"] = float(((eep[1:] - eep[:-1]).norm(dim=1) / e.step_dt).median())
        out["held"] = float(D[-1, i, c["gz"]] > 0.245 and D[-1, i, c["relx"]:c["relz"] + 1].norm() < 0.10)
        out["Hfj"] = float(D[WIN["H"][0]:WIN["H"][1], i, c["fj"]].mean())
        return out

    stats = [per_env(i) for i in range(n)]
    lines = [f"# {args_cli.label}  dt={cfg.sim.dt} decimation={cfg.decimation}  gear contact/rest offset="
             f"{cp.contact_offset}/{cp.rest_offset}  reps={args_cli.reps}  (values = mean over reps; held = count)",
             f"{'damp':>5} {'cmd':>5} {'armN':>5} {'gripN':>5} | {'F:rms':>6} {'F:max':>6} | {'H:rms':>6} {'H:max':>6} {'H:fj':>5} |"
             f" {'L:rms':>6} {'L:max':>6} {'jit_mm':>6} {'EEspd':>5} | {'rise':>4} {'held':>5}"]
    for key in keys:
        idx = [i for i, v in enumerate(variants) if v == key]
        m = {k: sum(stats[i][k] for i in idx) / len(idx) for k in stats[idx[0]]}
        held = int(sum(stats[i]["held"] for i in idx))
        lines.append(f"{key[0]:5.1f} {key[1]:5.2f} {key[2]:5.2f} {key[3]:5.3f} | {m['Frms']:6.3f} {m['Fmax']:6.2f} |"
                     f" {m['Hrms']:6.3f} {m['Hmax']:6.2f} {m['Hfj']:5.3f} | {m['Lrms']:6.3f} {m['Lmax']:6.2f} {m['jit']:6.2f}"
                     f" {m['eespd']:5.2f} | {m['rise']:4.0f} {held:2d}/{len(idx)}")
    txt = "\n".join(lines)
    print("RESULT_BEGIN\n" + txt + "\nRESULT_END", flush=True)
    if args_cli.dump:
        torch.save({"cols": COLS, "data": D, "variants": variants, "summary": txt}, args_cli.dump)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
