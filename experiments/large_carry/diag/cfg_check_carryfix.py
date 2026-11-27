import sys, os
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import yaml, re
from isaaclab_tasks.utils import parse_env_cfg
import isaaclab_tasks, shelf_retrieval.tasks  # noqa
class L(yaml.SafeLoader): pass
L.add_multi_constructor("", lambda l, s, n: l.construct_sequence(n) if isinstance(n, yaml.SequenceNode) else (l.construct_mapping(n) if isinstance(n, yaml.MappingNode) else l.construct_scalar(n)))
ref = yaml.load(open(os.path.expanduser("~/locked_checkpoints/place_carry_holdorig_model_4123/params/env.yaml")), Loader=L)
norm = lambda v: re.sub(r"\s+", "", str(v)).replace("(", "[").replace(")", "]")
for task in ("Isaac-ShelfRetrieval-Place-CarryFix-V0", "Isaac-ShelfRetrieval-Place-CarryFix-Large-V0"):
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=4); d = cfg.to_dict()
    print("==", task, "| gear", os.path.basename(cfg.scene.object.spawn.usd_path), cfg.scene.object.spawn.mass_props.mass, "| grasp_finger_lo", getattr(cfg, "grasp_finger_lo", "default 0.30"))
    rr, rc = ref["rewards"], d["rewards"]
    for k in sorted(set(rr) | set(rc)):
        a, b = rr.get(k), rc.get(k)
        if a is None or b is None:
            print(f"  only in {'new' if a is None else '4123'}: {k} weight {(b or a).get('weight') if isinstance(b or a, dict) else b or a}"); continue
        if a is None and b is None: continue
        if not isinstance(a, dict) or not isinstance(b, dict):
            if norm(a) != norm(b): print("  DIFF", k, a, b)
            continue
        fa, fb = str(a.get("func")).split(":")[-1], str(getattr(b.get("func"), "__name__", b.get("func"))).split(".")[-1]
        diffs = []
        if float(a.get("weight")) != float(b.get("weight")): diffs.append(f"weight {a.get('weight')} -> {b.get('weight')}")
        if fa != fb: diffs.append(f"func {fa} -> {fb}")
        pa, pb = a.get("params") or {}, b.get("params") or {}
        for pk in sorted(set(pa) | set(pb)):
            if norm(pa.get(pk)) != norm(pb.get(pk)) and not (isinstance(pa.get(pk), dict) and "name" in str(pa.get(pk))): diffs.append(f"{pk}: {pa.get(pk)} -> {pb.get(pk)}")
        if diffs: print("  DIFF", k, "|", "; ".join(diffs))
    print("  obs terms:", list(d["observations"]["policy"].keys())[-7:])
    ta, tb = ref["terminations"], d["terminations"]; print("  terminations same keys:", sorted(k for k in ta if ta[k]) == sorted(k for k in tb if tb[k]))
    print("  episode_length_s", cfg.episode_length_s, "ref", ref["episode_length_s"], "| arm clip", cfg.actions.arm_action.clip)
import gymnasium as gym
env = gym.make("Isaac-ShelfRetrieval-Place-CarryFix-Large-V0", cfg=parse_env_cfg("Isaac-ShelfRetrieval-Place-CarryFix-Large-V0", device="cuda:0", num_envs=4))
e = env.unwrapped; obs, _ = env.reset(); print("OBS shape", obs["policy"].shape, "last 3 (gear axis, flat gear)", obs["policy"][0, -3:].tolist())
os._exit(0)
