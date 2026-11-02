"""Can the gripper pull the gear off the GearBase axle? (diagnostic, no training)

Phase 1 (0..T_POLICY): the trained policy runs until it grips the gear on the axle.
Phase 2: the arm is driven by differential IK to raise the EE straight up by RISE m over T_PULL steps
(orientation held), while the gripper target is held at --grip (default 0.8 = clip max).
Reports how high the gear gets and whether it stays between the fingers.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-ShelfRetrieval-Pregrasp-GearBase-V0")
parser.add_argument("--checkpoint", default="")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--t_policy", type=int, default=60)
parser.add_argument("--t_pull", type=int, default=60)
parser.add_argument("--rise", type=float, default=0.10)
parser.add_argument("--grip", type=float, default=0.8)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--scripted", type=str, default="",
                    help="comma list of EE grasp heights: skip the policy, descend straight down from the reset pose "
                         "to the gear centre at each height (envs split across heights), close, then pull up")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import shelf_retrieval.tasks  # noqa: E402, F401
from shelf_retrieval.tasks.manager_based.shelf_retrieval import mdp  # noqa: E402

ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = 20.0
    env = gym.make(args.task, cfg=cfg)
    e = env.unwrapped
    dev = e.device
    obs, _ = env.reset()

    if args.scripted:
        return scripted(env, e, dev)
    sd = torch.load(args.checkpoint, map_location=dev, weights_only=False)["actor_state_dict"]
    dims = [sd[f"mlp.{i}.weight"].shape for i in (0, 2, 4, 6)]
    layers = []
    for i, (o, n_in) in enumerate(dims):
        layers.append(torch.nn.Linear(n_in, o))
        if i < 3:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers).to(dev)
    actor.load_state_dict({k.replace("mlp.", ""): v for k, v in sd.items() if k.startswith("mlp.")})

    robot, obj, ee = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
    arm_ids = robot.find_joints(ARM, preserve_order=True)[0]
    fid = robot.find_joints(["finger_joint"])[0][0]
    bid = robot.find_bodies("wrist_3_link")[0][0]
    jac_bid = bid - 1 if robot.is_fixed_base else bid
    default = robot.data.default_joint_pos[:, arm_ids]
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
                                  num_envs=e.num_envs, device=dev)
    org = e.scene.env_origins
    rows = []
    hold_cfg = e.reward_manager.get_term_cfg("grasp_hold")
    hold_new, hold_old = [], []  # grasp_hold term as configured for this task / the plain v2.1 grasp check
    with torch.inference_mode():
        for t in range(args.t_policy + args.t_pull):
            if t < args.t_policy:
                a = actor(obs["policy"])
            else:
                if t == args.t_policy:
                    p0, q0 = robot.data.body_pos_w[:, bid].clone(), robot.data.body_quat_w[:, bid].clone()
                    gz0 = obj.data.root_pos_w[:, 2].clone()
                k = min(1.0, (t - args.t_policy + 1) / (0.75 * args.t_pull))
                goal = p0.clone()
                goal[:, 2] += args.rise * k
                rp, rq = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, goal, q0)
                ik.set_command(torch.cat([rp, rq], 1))
                cp, cq = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w,
                                                   robot.data.body_pos_w[:, bid], robot.data.body_quat_w[:, bid])
                J = robot.root_physx_view.get_jacobians()[:, jac_bid, :, arm_ids]
                q_des = ik.compute(cp, cq, J, robot.data.joint_pos[:, arm_ids])
                a = torch.zeros(e.num_envs, 7, device=dev)
                a[:, :6] = (q_des - default) / 0.5
                a[:, 6] = (args.grip - 0.4) / 0.4
            obs, _, _, _, _ = env.step(a)
            # both masks are cached per step by the reward manager's call, so these read the values it paid
            hold_new.append(hold_cfg.func(e, **hold_cfg.params).cpu())
            hold_old.append(mdp.object_grasped(e, finger_cfg=hold_cfg.params["finger_cfg"]).cpu())
            gp = obj.data.root_pos_w - org
            ep = ee.data.target_pos_w[:, 0] - org
            rows.append(torch.stack([gp[:, 2], ep[:, 2], robot.data.joint_pos[:, fid],
                                     torch.norm(obj.data.root_pos_w - ee.data.target_pos_w[:, 0], dim=1)], 1).cpu())
    D = torch.stack(rows)  # T, N, 4
    HN, HO = torch.stack(hold_new), torch.stack(hold_old)  # T, N
    tp = args.t_policy
    gz, ez, fj, dist = D[..., 0], D[..., 1], D[..., 2], D[..., 3]
    gripping = (fj[tp - 1] > 0.3) & (dist[tp - 1] < 0.07)
    print("RESULT_BEGIN")
    print(f"grip target {args.grip}, rise {args.rise} m over {args.t_pull} steps, envs {e.num_envs}")
    print(f"gripping at hand-over (fj>0.3 & dist<7cm): {int(gripping.sum())}/{e.num_envs}")
    print(f"EE z  : before {ez[tp-1].mean():.3f} -> end {ez[-1].mean():.3f}")
    print(f"gear z: before {gz[tp-1].mean():.4f} -> max {gz[tp:].max(0).values.mean():.4f} -> end {gz[-1].mean():.4f}")
    m = gripping
    if m.any():
        print(f"  gripping envs: gear end z q10/q50/q90 "
              f"{gz[-1, m].quantile(.1):.3f}/{gz[-1, m].median():.3f}/{gz[-1, m].quantile(.9):.3f}; "
              f"lifted >0.245 at end {int((gz[-1, m] > 0.245).sum())}/{int(m.sum())}; "
              f"still in hand (dist<7cm) {int((dist[-1, m] < 0.07).sum())}/{int(m.sum())}; fj end {fj[-1, m].median():.2f}")
    lifted = gz[-1] > 0.245
    old_h, new_h = HO[tp - 1] > 0, HN[tp - 1] > 0
    print(f"grasp_hold term: {hold_cfg.func.__name__}")
    print(f"policy phase steps: plain grasp check {100 * HO[:tp].mean():.1f}% | grasp_hold paid {100 * HN[:tp].mean():.1f}%")
    print(f"at hand-over: plain grasp check passes {int(old_h.sum())}/{e.num_envs}; of those lifted by the pull "
          f"{int((old_h & lifted).sum())}, not lifted {int((old_h & ~lifted).sum())}")
    for name, m in (("check passes & NOT lifted", old_h & ~lifted), ("check passes & lifted", old_h & lifted)):
        if m.any():
            print(f"  {name:26s} n={int(m.sum()):2d}: grasp_hold at hand-over = {HN[tp-1, m].mean():.2f} "
                  f"(old check {HO[tp-1, m].mean():.2f}); gear z {gz[tp-1, m].median():.4f}; "
                  f"grasp_hold paid over policy phase {100 * HN[:tp, m].mean():.1f}% of steps "
                  f"(old {100 * HO[:tp, m].mean():.1f}%)")
    for t in range(tp - 5, tp + args.t_pull, 10):
        print(f"  t{t:3d} gz {gz[t].median():.4f} ez {ez[t].median():.3f} fj {fj[t].median():.2f} dist {dist[t].median():.3f}")
    print("RESULT_END", flush=True)
    env.close()


def scripted(env, e, dev):
    """open -> descend straight down to the gear centre at height z -> close to --grip -> pull up --rise"""
    heights = [float(x) for x in args.scripted.split(",")]
    n = e.num_envs
    zg = torch.tensor([heights[i % len(heights)] for i in range(n)], device=dev)
    robot, obj, ee = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
    arm_ids = robot.find_joints(ARM, preserve_order=True)[0]
    fid = robot.find_joints(["finger_joint"])[0][0]
    bid = robot.find_bodies("wrist_3_link")[0][0]
    jac_bid = bid - 1 if robot.is_fixed_base else bid
    default = robot.data.default_joint_pos[:, arm_ids]
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
                                  num_envs=n, device=dev)
    org = e.scene.env_origins
    T_SET, T_DOWN, T_HOLD, T_CLOSE, T_HOLD2, T_UP = 10, 40, 10, 20, 10, 50
    rows = []
    with torch.inference_mode():
        for t in range(T_SET + T_DOWN + T_HOLD + T_CLOSE + T_HOLD2 + T_UP):
            if t == 0:
                q0 = robot.data.body_pos_w[:, bid], robot.data.body_quat_w[:, bid]
                wq = robot.data.body_quat_w[:, bid].clone()
                off = robot.data.body_pos_w[:, bid] - ee.data.target_pos_w[:, 0]  # wrist - EE point (orientation fixed)
                ee0 = ee.data.target_pos_w[:, 0].clone()
                c = obj.data.root_pos_w.clone()
                c[:, 0] += 0.0203  # gear mesh origin -> bbox centre (commit 12ec64b)
                target = torch.stack([c[:, 0], c[:, 1], org[:, 2] + zg], 1)
            u = t - T_SET
            k_down = min(1.0, max(0.0, (u + 1) / T_DOWN))
            ee_goal = ee0 + (target - ee0) * k_down
            u_up = t - (T_SET + T_DOWN + T_HOLD + T_CLOSE + T_HOLD2)
            if u_up >= 0:
                ee_goal = target.clone()
                ee_goal[:, 2] += args.rise * min(1.0, (u_up + 1) / (0.75 * T_UP))
            closing = t >= T_SET + T_DOWN + T_HOLD
            rp, rq = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, ee_goal + off, wq)
            ik.set_command(torch.cat([rp, rq], 1))
            cp, cq = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w,
                                               robot.data.body_pos_w[:, bid], robot.data.body_quat_w[:, bid])
            J = robot.root_physx_view.get_jacobians()[:, jac_bid, :, arm_ids]
            q_des = ik.compute(cp, cq, J, robot.data.joint_pos[:, arm_ids])
            a = torch.zeros(n, 7, device=dev)
            a[:, :6] = (q_des - default) / 0.5
            a[:, 6] = (args.grip - 0.4) / 0.4 if closing else -1.0
            env.step(a)
            gp = obj.data.root_pos_w - org
            ep = ee.data.target_pos_w[:, 0] - org
            rows.append(torch.stack([gp[:, 2], ep[:, 2], robot.data.joint_pos[:, fid],
                                     torch.norm(obj.data.root_pos_w - ee.data.target_pos_w[:, 0], dim=1),
                                     ep[:, 0], ep[:, 1], gp[:, 0], gp[:, 1]], 1).cpu())
    D = torch.stack(rows)
    tc = T_SET + T_DOWN + T_HOLD + T_CLOSE + T_HOLD2
    print("RESULT_BEGIN")
    print(f"scripted top-down grasp, grip target {args.grip}, rise {args.rise} m; gear centre x,y "
          f"{(c[0, 0] - org[0, 0]):.4f},{(c[0, 1] - org[0, 1]):.4f}")
    for h in heights:
        m = (zg.cpu() - h).abs() < 1e-6
        d = D[:, m]
        print(f"EE z {h:.3f} ({int(m.sum())} envs): EE reached z {d[tc-1, :, 1].mean():.3f} xy err "
              f"{float(torch.norm(d[tc-1, :, 4:6] - (c[m.to(dev)][:, :2] - org[m.to(dev)][:, :2]).cpu(), dim=1).mean())*100:.1f} cm | "
              f"fj after close {d[tc-1, :, 2].mean():.2f} | gear z before {d[T_SET+T_DOWN-1, :, 0].mean():.4f} "
              f"after close {d[tc-1, :, 0].mean():.4f} -> end {d[-1, :, 0].mean():.4f} | lifted>0.245 at end "
              f"{int((d[-1, :, 0] > 0.245).sum())}/{int(m.sum())} | fj end {d[-1, :, 2].mean():.2f}", flush=True)
    print("RESULT_END", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
    app.close()
