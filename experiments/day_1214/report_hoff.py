"""12-14 report for experiment 1 (hybrid hand-off streak K=10 vs the adopted chains of day_1211, same seeds)."""
import os, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); S = (42, 7, 123, 1001, 2002); O = "experiments/day_1214/hoff"
L = ["# Hybrid hand-off fix: hold the lift for 10 steps before handing off (2026-12-14)", "",
     "Eval only, no training. Same adopted hybrid chains as `experiments/day_1211` (carry, planner, insertion), 5 seeds × 256 envs.",
     "Original rule: hand off at the first step where the gear is held and 5 cm above its rest height. New rule (`experiments/day_1214/run_hoff.py`):",
     "the same condition for 10 consecutive steps. Baseline = same-code rerun with the original rule (hoff/<gear>_k1_s<seed>.pt) where it exists, else the stored adopted file. 'Lost before cuRobo' = handed off but the gear was not in the hand at the start of the cuRobo move.", "",
     "| gear | seated, baseline (per seed) | seated, K=10 (per seed) | change | confirmation 1001/2002 baseline → K=10 | handed off | lost before cuRobo |",
     "|---|---|---|---|---|---|---|"]
for g in ("medium", "large", "small"):
    P = open(f"experiments/day_1211/adopted_{g}.txt").read().split()[0]
    A, B, nh, lb = [], [], [0, 0], [0, 0]
    for s in S:
        fb = f"{O}/{g}_k10_s{s}.pt"
        if not os.path.exists(fb): continue
        base = f"{O}/{g}_k1_s{s}.pt" if os.path.exists(f"{O}/{g}_k1_s{s}.pt") else f"{P}_s{s}.pt"
        for k, f in enumerate((base, fb)):
            d = torch.load(f, weights_only=False); v = float(d["seated"].float().mean()) * 100
            (A if k == 0 else B).append(v); H = d["t_hand"] >= 0
            nh[k] += int(H.sum()); lb[k] += int((H & ~d["bheld"].bool()).sum())
    if not B: continue
    m = lambda x: sum(x) / len(x); c = lambda x: m(x[3:]) if len(x) == 5 else float("nan")
    L.append(f"| {g} | {m(A):.1f} % ({' / '.join(f'{x:.1f}' for x in A)}) | **{m(B):.1f} %** ({' / '.join(f'{x:.1f}' for x in B)}) | {m(B) - m(A):+.1f} | "
             f"{c(A):.1f} → {c(B):.1f} % | {nh[0]} → {nh[1]} | {lb[0]} → {lb[1]} |")
L += ["", "Adoption rule as before (5-seed mean higher; the confirmation seeds are reported). Not written into any adopted_*.txt by this script."]
open("experiments/2026-12-14_hoff_fix.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[6:]))
