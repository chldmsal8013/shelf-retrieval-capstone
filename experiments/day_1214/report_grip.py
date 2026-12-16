"""12-14 report for experiment 2 (grip stiffness / friction, eval only) vs the adopted hybrid chains of day_1211, same seeds.
Also: how many straight grasps (in-hand < 15 deg at the carry hand-off) slip out in the insertion phase (12-13 failure class)."""
import os, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); O = "experiments/day_1214/grip"
B = open(f"{O}/best.txt").read().strip() if os.path.exists(f"{O}/best.txt") else None
DESC = {"S3": "finger drive stiffness × 3", "F1": "friction 1.0 (robot + gear)", "S3F1": "both"}
def stats(f):
    d = torch.load(f, weights_only=False); h = torch.load(f.replace(".pt", "_hyb.pt"), weights_only=False)
    t0 = h["t_seg"]; good = (d["t_hand"] >= 0) & (d["hand"][:, 3] < 15) & (t0 >= 0); tl = d["t_loss"]
    slip = good & ~d["seated"].bool() & (tl >= t0) & (d["t_rel"] < 0)
    return float(d["seated"].float().mean()) * 100, int(good.sum()), int(slip.sum()), int((d["term"] == 2).sum())
L = ["# Grip test: firmer / grippier hand, eval only (2026-12-14)", "",
     "Adopted hybrid chains of `experiments/day_1211`, original hand-off rule, 256 envs per seed. Variants set after the scene is built",
     "(`experiments/day_1214/run_grip.py`); no policy was trained with them. 'Slip' = straight grasp (in-hand < 15° at the carry hand-off)",
     "that leaves the hand during the insertion phase without being released (the 12-13 failure class). Baseline = same-code rerun, original grip and hand-off (hoff/<gear>_k1_s<seed>.pt).", "",
     "| gear | variant | seeds | seated: baseline → variant | straight grasps | slips: baseline → variant | drop terminations: baseline → variant |",
     "|---|---|---|---|---|---|---|"]
for g in ("medium", "large", "small"):
    P = open(f"experiments/day_1211/adopted_{g}.txt").read().split()[0]
    for v in ("S3", "F1", "S3F1"):
        S = [s for s in (42, 7, 123, 1001, 2002) if os.path.exists(f"{O}/{g}_{v}_s{s}.pt")]
        if not S: continue
        K = "experiments/day_1214/hoff"; a = [stats(f"{K}/{g}_k1_s{s}.pt" if os.path.exists(f"{K}/{g}_k1_s{s}.pt") else f"{P}_s{s}.pt") for s in S]; b = [stats(f"{O}/{g}_{v}_s{s}.pt") for s in S]
        m = lambda x, k: sum(y[k] for y in x) / len(x); t = lambda x, k: sum(y[k] for y in x)
        L.append(f"| {g} | {v} ({DESC[v]}) | {'/'.join(map(str, S))} | {m(a, 0):.1f} → **{m(b, 0):.1f} %** ({m(b, 0) - m(a, 0):+.1f}) | "
                 f"{t(a, 1)} → {t(b, 1)} | {t(a, 2)} → {t(b, 2)} | {t(a, 3)} → {t(b, 3)} |")
L += ["", f"Best variant on 42/7/123 (medium + large): {B}. Not adopted anywhere: the policies were trained with the original gripper."]
open("experiments/2026-12-14_grip_test.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[6:]))
