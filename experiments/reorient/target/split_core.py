"""Split the recorded bridge-end states (insert_bridge/record/{train,test}.pt) into 'core' (the bridge reached its goal: held,
tilt < 10 deg, xy < 4 mm, |z - 0.48| < 1 cm; pipeline_shelf.py FEAS 'REACHED') and the rest, to check from which states
InsertFromBridge model_5700 seats."""
import torch, os
D = os.path.expanduser("~/shelf_retrieval/experiments/")
for part in ("train", "test"):
    S = torch.load(D + f"insert_bridge/record/{part}.pt", map_location="cpu", weights_only=False)
    n = len(S["q"])
    core = S["held"].bool() & (S["tilt"] < 10) & (S["xy_mm"] < 4) & ((S["gear"][:, 2] - 0.48).abs() < 0.01)
    for tag, m in (("core", core), ("noncore", ~core)):
        o = {k: (v[m] if torch.is_tensor(v) and v.shape[:1] == (n,) else v) for k, v in S.items()}
        torch.save(o, D + f"reorient/target/bridge_{part}_{tag}.pt"); print(part, tag, int(m.sum()))
