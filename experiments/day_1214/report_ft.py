"""12-14 report for stage_ft.sh RM / GF: best candidate vs the current chain, per seed, drops, straight-grasp slips (12-13 class)."""
import os, sys, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); X = sys.argv[1]; O = f"experiments/day_1214/{X}"; S = (42, 7, 123, 1001, 2002)
best, m5, mc = open(f"{O}/best.txt").read().split(); k = best.split("model_")[-1].replace(".pt", "")
if X == "RM": cur = open("experiments/day_1211/adopted_allrl_medium.txt").read().split()[0]; t0k = "t_ro"
else: cur = "experiments/day_1214/hoff/medium_k10"; t0k = "t_seg"
def st(p):
    r = []
    for s in S:
        d = torch.load(f"{p}_s{s}.pt", weights_only=False); h = torch.load(f"{p}_s{s}_hyb.pt", weights_only=False)
        t0 = d["t_ro"] if t0k == "t_ro" else h["t_seg"]; good = (d["t_hand"] >= 0) & (d["hand"][:, 3] < 15) & (t0 >= 0)
        slip = good & ~d["seated"].bool() & (d["t_loss"] >= t0) & (d["t_rel"] < 0)
        r.append((float(d["seated"].float().mean()) * 100, int((d["term"] == 2).sum()), int(good.sum()), int(slip.sum())))
    return r
a, b = st(cur), st(f"{O}/e2e/c{k}")
mean = lambda r, i: sum(x[i] for x in r) / len(r); tot = lambda r, i: sum(x[i] for x in r)
title = {"RM": "All-RL medium Reorient with stronger drop / slip penalties", "GF": "Hybrid medium insertion trained with gripper friction 1.0"}[X]
L = [f"# {X}: {title} (2026-12-14)", "", f"**Status:** {open(f'{O}/status.txt').read().strip()}", "",
     f"Training run `{open(f'{O}/run.txt').read().strip()}`; candidate `{best}`. Current chain files: `{cur}_s<seed>.pt`.", "",
     "| | current | candidate |", "|---|---|---|",
     f"| seated, 5-seed mean | {mean(a, 0):.1f} % ({' / '.join(f'{x[0]:.1f}' for x in a)}) | **{mean(b, 0):.1f} %** ({' / '.join(f'{x[0]:.1f}' for x in b)}) |",
     f"| confirmation 1001/2002 | {(a[3][0] + a[4][0]) / 2:.1f} % | {(b[3][0] + b[4][0]) / 2:.1f} % |",
     f"| drop terminations (5 × 256 envs) | {tot(a, 1)} | {tot(b, 1)} |",
     f"| straight grasps (in-hand < 15° at the carry hand-off) | {tot(a, 2)} | {tot(b, 2)} |",
     f"| of those, slipped out after the insertion / Reorient start | {tot(a, 3)} | {tot(b, 3)} |", ""]
if X == "GF": L += ["The candidate is evaluated with friction 1.0 (the setting it was trained with); the current chain with the original 0.5.",
                    "Not written into any adopted_*.txt: it changes the simulated gripper, which is a decision for the user.", ""]
sk = sorted(int(f.split("_s42")[0].split("/c")[-1]) for f in os.popen(f"ls {O}/e2e/c*_s42.pt").read().split())
L.append("Seed 42 per checkpoint: " + " · ".join(f"model_{c} {float(torch.load(f'{O}/e2e/c{c}_s42.pt', weights_only=False)['seated'].float().mean()) * 100:.1f} %" for c in sk))
open(f"experiments/2026-12-14_{X}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[:3]))
