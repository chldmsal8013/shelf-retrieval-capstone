"""Play a checkpoint on Place-LowStart-Large-3Axle-V0 (normal starts: SHELF_PLACE_LOWSTART_BAND_FRAC=0), 4 envs,
<= 300 steps, deterministic policy. 2x2 tiled close-up of each env's large axle (--norender: no video, same sim).
Per env (first episode) prints a class: inserted / drop / A_tilt_in_grip / B_bounce_off_tip / other.
  A: gear tilted > 10 deg (vs world z) while still held, within the 5 steps before the grasp ended
  B: grasp ended with gear tilt <= 10 deg and xy <= 4 mm of the axle, but not inserted (gear ends off the axle)"""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser(); p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-LowStart-Large-3Axle-V0")
p.add_argument("--num_envs", type=int, default=4); p.add_argument("--seed", type=int, default=42)
p.add_argument("--steps", type=int, default=300); p.add_argument("--out", default=""); p.add_argument("--label", default="")
p.add_argument("--norender", action="store_true"); p.add_argument("--show", type=int, nargs="*", default=None)
p.add_argument("--eye", type=float, nargs=3, default=[0.165, 0.52, 0.40]); p.add_argument("--lookat", type=float, nargs=3, default=[-0.0555, 0.62, 0.365])
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True; a.enable_cameras = True; sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch, numpy as np  # noqa
from rsl_rl.runners import OnPolicyRunner  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from PIL import Image, ImageDraw, ImageFont
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.rewards.action_rate.weight = -0.005
for _c in vars(cfg.commands).values():
    if hasattr(_c, "debug_vis"): _c.debug_vis = False
cfg.viewer.origin_type = "env"; cfg.viewer.env_index = 0; cfg.viewer.eye = tuple(a.eye); cfg.viewer.lookat = tuple(a.lookat)
agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a); agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg, render_mode="rgb_array")); e = env.unwrapped
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.checkpoint)
pol = runner.get_inference_policy(device="cuda:0")
N = e.num_envs; dev = e.device; robot = e.scene["robot"]; SHOW = a.show if a.show else list(range(min(N, 4)))
_pre = cfg.commands.object_pose.ranges; PX = np.array([_pre.pos_x[0], _pre.pos_y[0]])
print("AXLE", PX.tolist(), "| START q per shown env", {i: np.round(robot.data.joint_pos[i, :6].cpu().numpy(), 3).tolist() for i in SHOW})
first = np.ones(N, bool); held_prev = np.zeros(N, bool); t_rel = np.full(N, -1); rel = {}
ins_ever = np.zeros(N, bool); drop = np.zeros(N, bool); hist = [[] for _ in range(N)]; fin = {}
FR = []; obs = env.get_observations()
with torch.inference_mode():
    for t in range(a.steps):
        obs, _, dones, _ = env.step(pol(obs))
        g = (e.scene["object"].data.root_pos_w - e.scene.env_origins).cpu().numpy(); q = e.scene["object"].data.root_quat_w.cpu().numpy()
        tl = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1))); xy = np.linalg.norm(g[:, :2] - PX, axis=1) * 1000
        held = e._grasp_streaks["grasp"]["mask"].cpu().numpy()
        ins = e._grasp_streaks.get("place_inserted", {"mask": torch.zeros(N, dtype=torch.bool)})["mask"].cpu().numpy()
        dn = dones.bool().cpu().numpy(); dr = e.termination_manager.get_term("object_dropping").cpu().numpy()
        for i in range(N):
            if not first[i]: continue
            if dn[i]:
                drop[i] |= bool(dr[i]); first[i] = False; fin[i] = fin.get(i, (g[i].copy(), tl[i], xy[i])); continue
            hist[i].append((t, bool(held[i]), tl[i], xy[i], g[i, 2]))
            ins_ever[i] |= bool(ins[i])
            if held_prev[i] and not held[i] and t_rel[i] < 0:
                t_rel[i] = t; hb = [h for h in hist[i][-6:-1] if h[1]]
                rel[i] = dict(tilt_held=max([h[2] for h in hb], default=tl[i]), xy=hist[i][-2][3], z=hist[i][-2][4])
            fin[i] = (g[i].copy(), tl[i], xy[i])
        held_prev = held.copy()
        if not a.norender:
            vc = e.viewport_camera_controller; tiles = []
            for i in SHOW:
                vc.set_view_env_index(i); vc.update_view_location(eye=a.eye, lookat=a.lookat); e.sim.render(); e.sim.render()
                tiles.append(np.asarray(Image.fromarray(e.render()).resize((640, 360) if len(SHOW) > 1 else (1280, 720))))
            FR.append((t, tiles, g, tl, xy, held, ins_ever.copy(), first.copy(), drop.copy()))
cls = {}
for i in range(N):
    if ins_ever[i]: c = "inserted"
    elif drop[i]: c = "drop"
    elif i in rel and rel[i]["tilt_held"] > 10: c = "A_tilt_in_grip"
    elif i in rel and rel[i]["xy"] <= 4: c = "B_bounce_off_tip"
    else: c = "other"
    cls[i] = c; r = rel.get(i, {}); gf, tf, xf = fin[i]
    if i not in SHOW and c == "inserted": continue
    print(f"CLASS env {i}: {c} | grasp ended t {t_rel[i]} tilt(held, last 5 steps) {r.get('tilt_held', float('nan')):.1f} xy {r.get('xy', float('nan')):.1f} mm z {r.get('z', float('nan')):.4f} "
          f"| end gear z {gf[2]:.4f} xy {xf:.1f} mm tilt {tf:.0f}{' (episode ended early)' if not first[i] else ''}")
print("SUMMARY", os.path.basename(a.checkpoint), "seed", a.seed, {k: sum(v == k for v in cls.values()) for k in set(cls.values())})
if not a.norender:
    import imageio
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22); fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    except Exception: font = fb = ImageFont.load_default()
    w = imageio.get_writer(a.out, fps=50, quality=8)
    for t, tiles, g, tl, xy, held, ie, fs, dp in FR:
        ims = []
        for i, fr in zip(SHOW, tiles):
            im = Image.fromarray(fr); d = ImageDraw.Draw(im)
            st = "INSERTED" if ie[i] else ("DROPPED (reset)" if dp[i] else ("new episode" if not fs[i] else ("HELD" if held[i] else "released")))
            col = (120, 255, 120) if ie[i] else ((255, 90, 90) if (dp[i] or (not held[i] and tl[i] > 10)) else (255, 255, 255))
            d.text((10, 8), f"env {i}  {st}", fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            d.text((10, 36), f"gear z {g[i, 2]:.3f}  xy {xy[i]:.1f} mm  tilt {tl[i]:.0f} deg", fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            ims.append(np.asarray(im))
        full = Image.fromarray(ims[0] if len(ims) == 1 else np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:4], 1)], 0)); d = ImageDraw.Draw(full)
        d.text((10, 694), f"{a.label}   step {t} ({t * 0.02:.2f} s)", fill=(255, 255, 0), font=fb, stroke_width=2, stroke_fill=(0, 0, 0))
        w.append_data(np.asarray(full))
    w.close(); print("VIDEO", a.out, len(FR), "frames")
sys.stdout.flush(); os._exit(0)
