"""Compare reorient success states (eval_reorient.py --save_states) with the InsertFromBridge start states (bridge-end core =
reorient/target/bridge_train_core.pt, and all 2,993 bridge-end states): gear z, xy to the axle, tilt, in-hand angle, gear linear
speed, arm joint speed, arm joints. Per quantity p10 / p50 / p90 and the share of reorient states inside the core p1-p99 range.
usage: python dist_compare.py <states.pt> [...]"""
import sys, torch
T = "experiments/reorient/target/"
C = torch.load(T + "bridge_train_core.pt", weights_only=False); A = torch.load("experiments/insert_bridge/record/train.pt", weights_only=False)
def feats(S):
    return {"gear z": S["gear"][:, 2], "xy mm": S["xy_mm"], "tilt deg": S["tilt"], "in-hand deg": S.get("inhand_bridge", S["inhand"]),
            "gear speed m/s": S["gear_vel"][:, :3].norm(dim=1), "arm qd rad/s": S["qd"][:, :6].norm(dim=1),
            **{n: S["q"][:, i] for i, n in enumerate(["pan", "lift", "elbow", "wrist1", "wrist2", "wrist3"])}}
qs = lambda v: "/".join(f"{x:.3g}" for x in torch.quantile(v.float(), torch.tensor([.1, .5, .9])).tolist())
fc, fa = feats(C), feats(A)
for f in sys.argv[1:]:
    S = torch.load(f, weights_only=False)
    if not S: print(f, "no states"); continue
    fr = feats(S); print(f"## {f}: {len(S['q'])} reorient success states")
    print("| quantity | reorient p10/50/90 | bridge core p10/50/90 | all bridge-end p10/50/90 | reorient inside core p1-p99 |"); print("|---|---|---|---|---|")
    inside_all = torch.ones(len(S["q"]), dtype=torch.bool)
    for k in fc:
        lo, hi = torch.quantile(fc[k].float(), 0.01), torch.quantile(fc[k].float(), 0.99); ins = (fr[k] >= lo) & (fr[k] <= hi); inside_all &= ins
        print(f"| {k} | {qs(fr[k])} | {qs(fc[k])} | {qs(fa[k])} | {ins.float().mean()*100:.0f}% |")
    print(f"| all quantities inside | | | | {inside_all.float().mean()*100:.0f}% |")
