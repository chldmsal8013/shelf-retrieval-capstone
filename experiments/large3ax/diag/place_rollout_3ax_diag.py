"""Deterministic rollout on Place-V0: one episode per env; where do held gears go, hovering, insertion."""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser(); p.add_argument("--task", default="Isaac-ShelfRetrieval-Place-V0")
p.add_argument("--num_envs", type=int, default=256); p.add_argument("--seed", type=int, default=7)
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
N, T = e.num_envs, int(e.max_episode_length); dev = e.device
_pre = cfg.commands.object_pose.ranges; P = torch.tensor([_pre.pos_x[0], _pre.pos_y[0], 0.365], device=dev); print("TARGET P", P.tolist())
alive = torch.ones(N, dtype=torch.bool, device=dev)
held_ever = torch.zeros(N, dtype=torch.bool, device=dev); lift_ever = held_ever.clone(); ins_ever = held_ever.clone()
held_steps = torch.zeros(N, device=dev); near_steps = held_steps.clone(); hover_steps = held_steps.clone()
dmin = torch.full((N,), 9.0, device=dev); xymin = dmin.clone(); depth_max = torch.zeros(N, device=dev)
end_pos = torch.zeros(N, 3, device=dev); end_held = held_ever.clone(); term = torch.zeros(N, dtype=torch.long, device=dev)
path = []  # mean held-gear position over time
last_held = torch.full((N, 3), float('nan'), device=dev)  # gear position at the last held step
last_held_t = torch.full((N,), -1, device=dev); drop_t = torch.full((N,), -1, device=dev); pre_drop = torch.zeros(N, 3, device=dev); g_prev = torch.zeros(N, 3, device=dev)
out_ever = torch.zeros(N, dtype=torch.bool, device=dev); turn_max = torch.full((N,), -180.0, device=dev)
obs = env.get_observations()
fin = torch.zeros(N, 3, device=dev); fin_tilt = torch.zeros(N, device=dev); fin_held = torch.zeros(N, dtype=torch.bool, device=dev); t_rel = torch.full((N,), -1, device=dev); was_held = torch.zeros(N, dtype=torch.bool, device=dev); rel_g = torch.zeros(N, 3, device=dev); rel_tilt = torch.zeros(N, device=dev)
with torch.inference_mode():
    for t in range(T):
        obs, _, dones, _ = env.step(pol(obs))
        g = e.scene["object"].data.root_pos_w - e.scene.env_origins
        held = e._grasp_streaks["grasp"]["mask"] & alive
        ins = e._grasp_streaks.get("place_inserted", {"mask": torch.zeros_like(held)})["mask"] & alive
        d = torch.norm(g - P, dim=1); xy = torch.norm(g[:, :2] - P[:2], dim=1)
        qq = e.scene["object"].data.root_quat_w; tl = torch.rad2deg(torch.acos((1 - 2 * (qq[:, 1] ** 2 + qq[:, 2] ** 2)).clamp(-1, 1)))
        live = alive & ~dones.bool()
        fin = torch.where(live[:, None], g, fin); fin_tilt = torch.where(live, tl, fin_tilt); fin_held = torch.where(live, held, fin_held)
        rl = live & was_held & ~held & (t_rel < 0); t_rel = torch.where(rl, t, t_rel); rel_g = torch.where(rl[:, None], g_prev, rel_g); rel_tilt = torch.where(rl, tl, rel_tilt)
        was_held = torch.where(live, held, was_held)
        hk = held & ~dones.bool()  # at a done step g is already the post-reset spawn pose
        last_held = torch.where(hk[:, None], g, last_held); last_held_t = torch.where(hk, t, last_held_t)
        held_ever |= held; lift_ever |= held & (g[:, 2] > 0.245); ins_ever |= ins
        held_steps += held; near = held & (xy < 0.03); near_steps += near
        hover_steps += near & (g[:, 2] > 0.345)  # held over the peg, gear bottom still above the axle top
        dmin = torch.where(held, torch.minimum(dmin, d), dmin); xymin = torch.where(held, torch.minimum(xymin, xy), xymin)
        depth_max = torch.where(held & (xy < 0.004), torch.maximum(depth_max, ((0.365 - g[:, 2]) / 0.065).clamp(0, 1)), depth_max)
        if held.any() and t % 50 == 0:
            gh = g[held]; az = torch.rad2deg(torch.atan2(gh[:, 1], gh[:, 0]))
            cc = 1 - torch.tanh(torch.norm(gh - P, dim=1) / 0.8)
            path.append((t, gh.mean(0).tolist(), int(held.sum()), float((gh[:, 0] < 0.5).float().mean()), float(az.mean()), float(cc.mean())))
        out_ever |= held & (g[:, 0] < 0.5); turn_max = torch.where(held & (g[:, 0] < 0.5), torch.maximum(turn_max, torch.rad2deg(torch.atan2(g[:, 1], g[:, 0]))), turn_max)
        nd = dones.bool() & alive
        if nd.any():
            tm = e.termination_manager
            dropm = nd & tm.get_term("object_dropping"); term[dropm] = 2; drop_t[dropm] = t; pre_drop[dropm] = g_prev[dropm]; term[nd & tm.get_term("robot_blowup")] = 3; term[nd & tm.get_term("time_out")] = 1
            end_pos[nd] = g[nd]; end_held[nd] = held[nd] | e._grasp_streaks["grasp"]["mask"][nd]
        alive &= ~nd
        g_prev = g.clone()
        if not alive.any(): break
    end_pos[alive] = g[alive]; end_held[alive] = held[alive]
f = lambda m: f"{100 * m.float().mean():5.1f}%"
print(f"RESULT {os.path.basename(a.checkpoint)} N {N} | held {f(held_ever)} lifted {f(lift_ever)} inserted {f(ins_ever)}")
print(f"RESULT term: timeout {f(term == 1)} drop {f(term == 2)} blowup {f(term == 3)} | held steps/ep {held_steps.mean():.0f} of {T}")
h = held_ever
if h.any():
    q = lambda x: np.percentile(x[h].cpu().numpy(), [10, 50, 90]).round(3).tolist()
    print(f"RESULT held envs: min dist to P_pre p10/50/90 {q(dmin)} | min xy to peg {q(xymin)}")
    print(f"RESULT reached xy<3cm {f(xymin[h] < 0.03)} xy<4mm {f(xymin[h] < 0.004)} | near-peg steps/env {near_steps[h].mean():.1f}, hovering {hover_steps[h].mean():.1f} | depth>0 {f(depth_max[h] > 0)} max {depth_max.max():.2f}")
    eh = end_held & h & False; ep = end_pos[eh]  # end_pos is read after the auto-reset: not used
    if eh.any():
        in1 = (ep[:, 0] > 0.55).float().mean(); in2 = (ep[:, 1] > 0.55).float().mean()
        print(f"RESULT held at end {f(eh)} : in shelf1 cavity (x>0.55) {100 * in1:.0f}%  in shelf2 (y>0.55) {100 * in2:.0f}%  mean pos {ep.mean(0).cpu().numpy().round(3).tolist()}")
print(f"RESULT held out of shelf1 (x<0.5) ever {f(out_ever)} | of those, max azimuth p50 {turn_max[out_ever].median() if out_ever.any() else float('nan'):.0f} deg, >45 deg {f(turn_max[out_ever] > 45) if out_ever.any() else '-'}")
if os.environ.get('DROPDUMP'): torch.save({'last_held': last_held.cpu(), 'last_held_t': last_held_t.cpu(), 'drop_t': drop_t.cpu(), 'pre_drop': pre_drop.cpu(), 'term': term.cpu(), 'out_ever': out_ever.cpu(), 'turn_max': turn_max.cpu()}, os.environ['DROPDUMP'])
# drop location = where the gear was last held: never held / in shelf 1 (x >= 0.55) / shelf-1 entrance (azimuth < 30 deg)
# / turning (azimuth >= 30 deg, y < 0.50) / near shelf 2 (y >= 0.50)
dm = term == 2
if dm.any():
    lh = last_held[dm]; never = torch.isnan(lh[:, 0]); lh = torch.nan_to_num(lh, nan=0.0)
    az = torch.rad2deg(torch.atan2(lh[:, 1], lh[:, 0]))
    near2 = ~never & (lh[:, 1] >= 0.50); in1 = ~never & ~near2 & (lh[:, 0] >= 0.55)
    ent = ~never & ~near2 & ~in1 & (az < 30); turn = ~never & ~near2 & ~in1 & ~ent
    n = int(dm.sum()); c = lambda m: f"{int(m.sum())} ({100 * float(m.sum()) / n:.0f}%)"
    print(f"RESULT drops {n}: never held {c(never)} | in shelf1 {c(in1)} | shelf1 entrance {c(ent)} | turning {c(turn)} | near shelf2 {c(near2)}")
    if (~never).any(): print(f"RESULT drop last-held pos mean {lh[~never].mean(0).cpu().numpy().round(3).tolist()} z p50 {lh[~never][:, 2].median():.3f}")
for t, m, n, fo, az, cc in path: print(f"PATH t{t:4d} held {n:3d} mean gear {np.round(m, 3).tolist()} x<0.5 {100 * fo:4.0f}% azimuth {az:5.1f} carry_coarse(0.8) {cc:.3f}")
fail = ~ins_ever & (term != 2)
PX = P[:2]
print(f"DIAG non-inserted non-drop {int(fail.sum())}: ")
for i in torch.nonzero(fail).flatten().tolist():
    print(f"DIAG env {i}: released t {int(t_rel[i])} at gear xy-off {1e3 * torch.norm(rel_g[i, :2] - PX):.1f} mm z {rel_g[i, 2]:.4f} tilt {rel_tilt[i]:.1f} | end held {bool(fin_held[i])} gear xy-off {1e3 * torch.norm(fin[i, :2] - PX):.1f} mm z {fin[i, 2]:.4f} tilt {fin_tilt[i]:.1f}")
ok = ins_ever & (t_rel >= 0)
if ok.any(): print(f"DIAG inserted envs: release t p50 {t_rel[ok].float().median():.0f}, release xy-off p50/p90 {1e3 * torch.quantile(torch.norm(rel_g[ok, :2] - PX, dim=1), 0.5):.1f}/{1e3 * torch.quantile(torch.norm(rel_g[ok, :2] - PX, dim=1), 0.9):.1f} mm, z p50 {rel_g[ok, 2].median():.4f}, end z p50 {fin[ok, 2].median():.4f}")
os._exit(0)
