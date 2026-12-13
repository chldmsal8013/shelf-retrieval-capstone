"""11-28 check (test only): does the shelf monitor's gear point cloud sit where the gear is? Compares the monitor's gear
points (env frame) with the gear root and with the env's own wall-contact term inputs, at reset and over 60 zero-action steps."""
import os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import gymnasium as gym, torch, numpy as np
from isaaclab_tasks.utils import parse_env_cfg
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
TASK = "Isaac-ShelfRetrieval-Place-CarryFix3-Large-V0"
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=8); cfg.seed = 42
env = gym.make(TASK, cfg=cfg); e = env.unwrapped; env.reset()
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/experiments/shelf_diag")); from shelf_monitor import ShelfMonitor, _qrot
MON = ShelfMonitor(e, cfg); obj = e.scene["object"]; O = e.scene.env_origins
print("gear pts local bbox", MON.gear_pts.min(0).values.tolist(), MON.gear_pts.max(0).values.tolist(), flush=True)
print("obj spawn usd", cfg.scene.object.spawn.usd_path, "scale", getattr(cfg.scene.object.spawn, "scale", None), flush=True)
act = torch.zeros(e.num_envs, e.action_manager.total_action_dim, device=e.device)
for t in range(61):
    if t in (0, 1, 30, 60):
        Pg = _qrot(obj.data.root_quat_w, MON.gear_pts[None].expand(e.num_envs, -1, -1)) + obj.data.root_pos_w[:, None, :] - O[:, None, :]
        r = (obj.data.root_pos_w - O)
        for i in range(3):
            print(f"t {t} env {i} root {r[i].cpu().numpy().round(3)} pts min {Pg[i].min(0).values.cpu().numpy().round(3)} max {Pg[i].max(0).values.cpu().numpy().round(3)} | wall term {float(e.reward_manager._term_names.index('gear_wall') >= 0)}", flush=True)
    env.step(act)
sys.stdout.flush(); os._exit(0)
