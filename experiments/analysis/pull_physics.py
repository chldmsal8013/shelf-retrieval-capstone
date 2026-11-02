"""GearBase physics probe (diagnostic, no training): does the pull direction / grasp offset / pull speed matter?

Each env runs one scripted variant: descend straight down from the reset pose to (gear centre + offset) at EE height
z, close the gripper to 0.8, wait, then move the EE by RISE along a direction tilted TILT deg from vertical toward
azimuth AZ (0 = +x, toward the back wall; 90 = +y), over T_UP steps. Orientation is held.
Reports per variant: gear lifted > 0.245 at the end, off the axle (> 0.220), max gear z, finger angle.
"""
import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-ShelfRetrieval-Pregrasp-GearBase-V0")
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--set", default="all", help="all | offsets (fine xy offset grid, vertical pull)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms, quat_apply  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import shelf_retrieval.tasks  # noqa: E402, F401

ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
RISE = 0.10
# name, z, dx, dy, tilt deg, azimuth deg, T_UP, hold steps after closing
V = [("vertical z.225", 0.225, 0, 0, 0, 0, 50, 10)]
V += [(f"vertical z{z:.3f}", z, 0, 0, 0, 0, 50, 10) for z in (0.215, 0.235, 0.240, 0.245)]
V += [(f"tilt {t} az {a}", 0.225, 0, 0, t, a, 50, 10) for t in (15, 30, 45) for a in (0, 90, 180, 270)]
V += [(f"offset dx {d*100:+.0f}cm", 0.225, d, 0, 0, 0, 50, 10) for d in (-0.02, -0.01, 0.01, 0.02)]
V += [(f"offset dy {d*100:+.0f}cm", 0.225, 0, d, 0, 0, 50, 10) for d in (-0.02, -0.01, 0.01, 0.02)]
V += [(f"fast T_UP {u}", 0.225, 0, 0, 0, 0, u, 10) for u in (5, 10, 20)]
if args.set == "offsets":
    V = [(f"offset dx {x*1000:+.0f}mm dy {y*1000:+.0f}mm", 0.225, x, y, 0, 0, 50, 10)
         for x in (-0.020, -0.015, -0.010, -0.005, 0.0, 0.005) for y in (-0.020, -0.015, -0.010, -0.005, 0.0, 0.005)]
else:
  V += [("no wait after close", 0.225, 0, 0, 0, 0, 50, 0), ("no wait + fast T_UP 10", 0.225, 0, 0, 0, 0, 10, 0)]


def main():
    vs = [v for v in V for _ in range(args.reps)]
    n = len(vs)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=n)
    cfg.seed = args.seed
    cfg.episode_length_s = 20.0
    env = gym.make(args.task, cfg=cfg)
    e = env.unwrapped
    dev = e.device
    env.reset()
    P = torch.tensor([v[1:] for v in vs], device=dev, dtype=torch.float)
    z, dx, dy, tilt, az, tup, hold = P.T
    robot, obj, ee = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
    arm_ids = robot.find_joints(ARM, preserve_order=True)[0]
    fid = robot.find_joints(["finger_joint"])[0][0]
    bid = robot.find_bodies("wrist_3_link")[0][0]
    jac_bid = bid - 1 if robot.is_fixed_base else bid
    default = robot.data.default_joint_pos[:, arm_ids]
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
                                  num_envs=n, device=dev)
    org = e.scene.env_origins
    T_SET, T_DOWN, T_HOLD, T_CLOSE = 10, 40, 10, 20
    t_close_end = T_SET + T_DOWN + T_HOLD + T_CLOSE
    T = t_close_end + 10 + 50 + 20
    th, ph = tilt * math.pi / 180, az * math.pi / 180
    dirv = torch.stack([torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph), torch.cos(th)], 1)
    gzs, fjs, eezs = [], [], []
    with torch.inference_mode():
        for t in range(T):
            if t == 0:
                wq = robot.data.body_quat_w[:, bid].clone()
                off = robot.data.body_pos_w[:, bid] - ee.data.target_pos_w[:, 0]
                ee0 = ee.data.target_pos_w[:, 0].clone()
                c = obj.data.root_pos_w.clone()
                c[:, 0] += 0.0203 + dx
                c[:, 1] += dy
                target = torch.stack([c[:, 0], c[:, 1], org[:, 2] + z], 1)
                # which world axis do the fingers close along? (wrist_3 local y, printed once)
                print("finger closing axis (wrist_3 y in world):",
                      quat_apply(wq[:1], torch.tensor([[0.0, 1.0, 0.0]], device=dev)).cpu().numpy().round(2), flush=True)
            k_down = min(1.0, max(0.0, (t - T_SET + 1) / T_DOWN))
            goal = ee0 + (target - ee0) * k_down
            u_up = t - (t_close_end + hold)  # per env
            k_up = ((u_up + 1) / (0.75 * tup)).clamp(0, 1)
            k_up = torch.where(u_up >= 0, k_up, torch.zeros_like(k_up))
            goal = goal + dirv * (RISE * k_up)[:, None]
            rp, rq = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, goal + off, wq)
            ik.set_command(torch.cat([rp, rq], 1))
            cp, cq = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w,
                                               robot.data.body_pos_w[:, bid], robot.data.body_quat_w[:, bid])
            J = robot.root_physx_view.get_jacobians()[:, jac_bid, :, arm_ids]
            q_des = ik.compute(cp, cq, J, robot.data.joint_pos[:, arm_ids])
            a = torch.zeros(n, 7, device=dev)
            a[:, :6] = (q_des - default) / 0.5
            a[:, 6] = 1.0 if t >= T_SET + T_DOWN + T_HOLD else -1.0
            env.step(a)
            gzs.append((obj.data.root_pos_w[:, 2] - org[:, 2]).cpu())
            fjs.append(robot.data.joint_pos[:, fid].cpu())
            eezs.append((ee.data.target_pos_w[:, 0, 2] - org[:, 2]).cpu())
    G, F, EZ = torch.stack(gzs), torch.stack(fjs), torch.stack(eezs)
    print("RESULT_BEGIN")
    print(f"{'variant':26s} lifted>0.245  off-axle>0.22  max gz   fj@close  EE z@close  EE end")
    i = 0
    for v in V:
        m = slice(i, i + args.reps)
        i += args.reps
        print(f"{v[0]:26s} {int((G[-1, m] > 0.245).sum())}/{args.reps}          {int((G[:, m].max(0).values > 0.22).sum())}/{args.reps}"
              f"           {float(G[:, m].max(0).values.mean()):.3f}    {float(F[t_close_end - 1, m].mean()):.2f}      "
              f"{float(EZ[t_close_end - 1, m].mean()):.3f}       {float(EZ[-1, m].mean()):.3f}", flush=True)
    print("RESULT_END", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
    app.close()
