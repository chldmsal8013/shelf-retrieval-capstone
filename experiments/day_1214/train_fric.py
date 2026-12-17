"""12-14 (user: grip check, item 3): run a training script (TRAIN_PY, default scripts/rsl_rl/train.py) unchanged, with the static and
dynamic friction of every robot shape and of the gear set to GRIP_FRIC right after the env is made (same change as run_grip.py in eval).
The shelf, base and axle keep their materials. Command line = the training script's."""
import os, sys, runpy
import gymnasium as gym
MU = float(os.environ.get("GRIP_FRIC", "1.0")); TP = os.path.expanduser(os.environ.get("TRAIN_PY", "~/shelf_retrieval/scripts/rsl_rl/train.py"))
_make = gym.make
def make(*a, **k):
    env = _make(*a, **k); sc = env.unwrapped.scene
    import torch
    for nm in ("robot", "object"):
        v = sc[nm].root_physx_view; m = v.get_material_properties(); b = m[0, 0].tolist()
        m[..., 0] = MU; m[..., 1] = MU; v.set_material_properties(m, torch.arange(v.count))
        print(f"GRIP_FRIC {nm}: {b} -> {v.get_material_properties()[0, 0].tolist()}", flush=True)
    return env
gym.make = make
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/rsl_rl")); sys.argv[0] = TP
runpy.run_path(TP, run_name="__main__")
