"""Eval for Grasp-FromPregrasp-Large-V0 (11-30). Same start for every method: the env's pre-grasp reset (EE 10 cm over the gear
root, +-5 mm xy / z, gripper yaw +-30 deg, gripper open; gear spawn randomisation as CarryFix), seed-fixed. First episode per env.
--policy: a checkpoint (rsl_rl, 44 obs / 7 actions: Grasp-FromPregrasp policies and CarryFix3 model_8800 alike), or "scripted"
  (vertical grasp as experiments/shelf_diag/vgrasp.py: DLS IK straight down at 1.5 mm/step to gear root + 13 mm, keeping the
  start orientation (the fingertips reach the floor first, EE ~32 mm over the root, as vgrasp.py), close 40 steps, lift at 2 mm/step
  to EE 10 cm over the start root, hold).
--rules on: the env as trained (success / push / tip terminations). off: those three terminations removed (time-out only), the
  same quantities measured; for comparing methods that do not stop at the 5 cm lift (model_8800 keeps carrying).
Per env: success (held = grasp mask + gear within 5 cm of the EE, lifted >= 5 cm, 10 steps), step of success, in-hand angle at
success, largest horizontal gear displacement before success ("pre-lift push"), largest gear tilt near the floor, drop (held >= 2 cm
up, then out of the hand and back on the floor), push / tip terminations (rules on).
Prints "EVAL {json}", writes --out json and --npz per-env arrays.
usage: python eval_grasp.py --policy <ckpt|scripted> --seed 42 [--rules on|off] [--episode_s 4] [--out x.json] [--npz x.npz]"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl"))
from isaaclab.app import AppLauncher
import cli_args  # noqa
p = argparse.ArgumentParser()
p.add_argument("--policy", required=True); p.add_argument("--seed", type=int, default=42); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--rules", choices=["on", "off"], default="on"); p.add_argument("--episode_s", type=float, default=None)
p.add_argument("--out", default=None); p.add_argument("--npz", default=None); p.add_argument("--label", default="")
p.add_argument("--task", default="Isaac-ShelfRetrieval-Grasp-FromPregrasp-Large-V0")
cli_args.add_rsl_rl_args(p); AppLauncher.add_app_launcher_args(p)
a, hy = p.parse_known_args(); a.headless = True; sys.argv = [sys.argv[0]] + hy
app = AppLauncher(a).app
import gymnasium as gym, torch, numpy as np  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa
import importlib.metadata as md  # noqa
from isaaclab_tasks.utils import parse_env_cfg  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
from shelf_retrieval.tasks.manager_based.shelf_retrieval.mdp import grasp_pregrasp as GP  # noqa
cfg = parse_env_cfg(a.task, device="cuda:0", num_envs=a.num_envs); cfg.seed = a.seed
cfg.rewards.action_rate.weight = -0.005
if a.episode_s: cfg.episode_length_s = a.episode_s
if a.rules == "off":
    cfg.terminations.gp_success = None; cfg.terminations.gp_pushed = None; cfg.terminations.gp_tipped = None
env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg)); e = env.unwrapped
N, dev = e.num_envs, e.device
robot, obj, eef, O = e.scene["robot"], e.scene["object"], e.scene["ee_frame"], e.scene.env_origins
SCRIPTED = a.policy == "scripted"
if not SCRIPTED:
    from rsl_rl.runners import OnPolicyRunner  # noqa
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point"); agent = cli_args.update_rsl_rl_cfg(agent, a)
    agent = handle_deprecated_rsl_rl_cfg(agent, md.version('rsl-rl-lib'))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0"); runner.load(a.policy)
    pol = runner.get_inference_policy(device="cuda:0")
else:
    arm = e.action_manager.get_term("arm_action"); SC = float(cfg.actions.arm_action.scale)
    OFF = (arm._offset if torch.is_tensor(arm._offset) else robot.data.default_joint_pos)[:, :6].double()
    E6 = 1e-6 * torch.eye(6, device=dev, dtype=torch.float64)[None]; I9 = torch.eye(9, device=dev, dtype=torch.float64)
    def ik(q, p_des, R_des, iters=8, lam=0.02):
        tgt = torch.cat([p_des, R_des[:, :, 0], R_des[:, :, 2]], 1)
        for _ in range(iters):
            r = GP._res9(q); err = tgt - r
            J = ((GP._res9((q[:, None, :] + E6).reshape(-1, 6)).reshape(-1, 6, 9) - r[:, None, :]) / 1e-6).transpose(1, 2)
            q = q + (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + lam ** 2 * I9, err[..., None]))[..., 0]
        return q
B = e._gp
obs = env.get_observations()
alive = torch.ones(N, dtype=torch.bool, device=dev)
R = {k: torch.zeros(N, device=dev) for k in ("succ", "t_succ", "inhand", "maxdisp", "maxtilt_floor", "drop", "raised", "push", "tip", "timeout", "blowup", "ik_err")}
R["ik_err"] = B["ik_err"].clone()
if SCRIPTED:
    QC = robot.data.joint_pos[:, :6].double().clone(); _, R_des = GP._fk(QC); P0, _ = GP._fk(QC)
    g0 = (obj.data.root_pos_w - O).double(); phase = torch.zeros(N, dtype=torch.long, device=dev); tph = torch.zeros_like(phase)
    tgt = P0.clone(); z_close = P0[:, 2].clone()
with torch.inference_mode():
    for t in range(int(e.max_episode_length) + 1):
        if SCRIPTED:
            if t == 3: g0 = (obj.data.root_pos_w - O).double()  # settled
            pc, _ = GP._fk(QC)
            tgt = torch.where((phase == 0)[:, None], torch.cat([g0[:, :2], (g0[:, 2:3] + 0.013)], 1), tgt)
            tgt = torch.where((phase == 2)[:, None], torch.cat([tgt[:, :2], (g0[:, 2:3] + 0.10)], 1), tgt)  # EE back to 10 cm over the start root: the fingertips stop on the floor ~32 mm over the root, so ~+7 cm for the gear
            stp = torch.where(phase == 0, 0.0015, 0.002).double()[:, None]
            dv = tgt - pc; n_ = dv.norm(dim=1, keepdim=True); dv = torch.where(n_ > stp, dv * stp / n_.clamp(min=1e-9), dv)
            mv = (phase == 0) | (phase == 2)
            QC = torch.where(mv[:, None], ik(QC, pc + dv, R_des), QC)
            act = torch.zeros(N, e.action_manager.total_action_dim, device=dev)
            act[:, :6] = ((QC - OFF) / SC).float(); act[:, 6] = torch.where(phase >= 1, 1.0, -1.0)
        else:
            act = pol(obs)
        obs, _, dones, _ = env.step(act)
        d = dones.bool()
        if SCRIPTED:
            tph += 1; pc2, _ = GP._fk(QC)
            n0 = (phase == 0) & ((pc2 - tgt).norm(dim=1) < 0.001); phase[n0] = 1; tph[n0] = 0; z_close[n0] = pc2[n0, 2]
            n1 = (phase == 1) & (tph >= 40); phase[n1] = 2; tph[n1] = 0
        nd = d & alive
        if nd.any():
            L = B["last"]; tm = e.termination_manager
            R["succ"][nd] = L["succ_ever"][nd].float(); R["t_succ"][nd] = L["t_succ"][nd].float(); R["inhand"][nd] = L["inhand"][nd]
            R["maxdisp"][nd] = L["maxdisp"][nd]; R["maxtilt_floor"][nd] = L["maxtilt_floor"][nd]; R["drop"][nd] = L["drop"][nd].float(); R["raised"][nd] = L["raised_ever"][nd].float()
            for k, tn in (("push", "gp_pushed"), ("tip", "gp_tipped"), ("timeout", "time_out"), ("blowup", "robot_blowup")):
                if tn in tm.active_terms: R[k][nd] = tm.get_term(tn)[nd].float()
        alive &= ~d
        if os.environ.get("GP_DEBUG") and t % 10 == 0:
            g = obj.data.root_pos_w - O; ee = eef.data.target_pos_w[:, 0, :] - O; fj = robot.data.joint_pos[:, robot.find_joints("finger_joint")[0][0]]
            print("DBG t", t, "phase", torch.bincount(phase, minlength=3).tolist() if SCRIPTED else "-", "rise mm p50", round(float((g[:, 2] - B["g0"][:, 2]).median()) * 1000, 1),
                  "ee-gear z mm", round(float((ee[:, 2] - g[:, 2]).median()) * 1000, 1), "gear-ee mm", round(float((g - ee).norm(dim=1).median()) * 1000, 1),
                  "finger p50", round(float(fj.median()), 3), "streak max", int(B["streak"].max()), "g0z", round(float(B["g0"][:, 2].median()), 4), flush=True)
        if not alive.any(): break
if os.environ.get("GP_KICK"):  # reset check: hold the new start pose, gripper open, 10 steps; the gear should not move
    with torch.inference_mode():
        a0 = robot.data.joint_pos[:, :6].double()
        for _ in range(10):
            act = torch.zeros(N, e.action_manager.total_action_dim, device=dev)
            if SCRIPTED: act[:, :6] = ((a0 - OFF) / SC).float()
            act[:, 6] = -1.0; env.step(act)
        print("KICK new-episode gear disp mm max", round(float(B["maxdisp"].max()) * 1000, 2), "p50", round(float(B["maxdisp"].median()) * 1000, 2),
              "floor tilt max", round(float(B["maxtilt_floor"].max()), 2), "ep len", int(e.episode_length_buf.max()), flush=True)
S = R["succ"].bool()
qs = lambda x: [round(v, 2) for v in torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()] if x.numel() else None
pc = lambda m: round(m.float().mean().item() * 100, 2)
r = dict(policy=a.policy, label=a.label, seed=a.seed, rules=a.rules, n=N, episode_steps=int(e.max_episode_length),
         success=pc(S), success_inhand_le15=pc(S & (R["inhand"] <= 15)), inhand_at_success_p10_50_90=qs(R["inhand"][S]),
         inhand_le15_of_success=pc(R["inhand"][S] <= 15) if S.any() else None,
         push_mm_all_p10_50_90=qs(R["maxdisp"] * 1000), push_mm_success_p10_50_90=qs(R["maxdisp"][S] * 1000),
         push_gt20mm=pc(R["maxdisp"] > 0.02), floor_tilt_ge20=pc(R["maxtilt_floor"] >= 20),
         drop=pc(R["drop"].bool()), raised=pc(R["raised"].bool()), term_push=pc(R["push"].bool()), term_tip=pc(R["tip"].bool()),
         timeout=pc(R["timeout"].bool()), blowup=pc(R["blowup"].bool()), success_step_p10_50_90=qs(R["t_succ"][S]),
         start_ik_err_mm_max=round(float(R["ik_err"].max()) * 1000, 2))
print("EVAL", json.dumps(r), flush=True)
if a.out: json.dump(r, open(a.out, "w"), indent=1)
if a.npz: np.savez(a.npz, **{k: v.cpu().numpy() for k, v in R.items()})
sys.stdout.flush(); os._exit(0)
