"""Tolerance table (12-01): model_5700 seated % per perturbed start condition, per seed and mean, plus the 0-15 / 15-30 in-hand bins
(pooled over seeds) and released / drop. usage: python tol_table.py > tolerance.md"""
import json, os, glob, re
H = os.path.dirname(os.path.abspath(__file__))
ORDER = ["base", "tilt2", "tilt5", "tilt10", "tilt15", "tilt20", "tilt30", "tilt45", "xy2", "xy4", "xy8", "xy12", "xy20", "xy30",
         "z+1", "z-1", "z+2", "z-2", "z+4", "z-4", "z+6", "z-6", "z-8", "z-10", "yaw30", "yaw90"]
LAB = lambda n: "none" if n == "base" else (f"tilt {n[4:]}°" if n.startswith("tilt") else (f"xy {n[2:]} mm" if n.startswith("xy") else (f"yaw {n[3:]}° (wrist 3)" if n.startswith("yaw") else f"height {n[1:]} cm")))
import torch
print("| start error | states kept | seed 42 | seed 7 | mean seated | Δ vs none | in-hand 0–15° | in-hand 15–30° | released | drop |")
print("|---|---|---|---|---|---|---|---|---|---|")
base = None
for n in ORDER:
    R = {s: json.load(open(f)) for s in (42, 7) for f in [os.path.join(H, "evals", f"{n}_s{s}.json")] if os.path.exists(f)}
    if not R: continue
    pt = os.path.join(H, "perturbed", f"{n}.pt"); kept = len(torch.load(pt, weights_only=False)["q"]) if os.path.exists(pt) else "-"
    m = sum(r["seated"] for r in R.values()) / len(R)
    if n == "base": base = m
    def b(k):
        nn = sum(r["bins"][k]["n"] for r in R.values()); ss = sum(r["bins"][k]["n"] * r["bins"][k]["seated"] / 100 for r in R.values())
        return f"{ss / nn * 100:.0f} % (n {nn})" if nn else "-"
    rel = sum(r["released"] for r in R.values()) / len(R); dr = sum(r["drop"] for r in R.values()) / len(R)
    sd = lambda s: f"{R[s]['seated']:.1f}" if s in R else "-"
    print(f"| {LAB(n)} | {kept}/257 | {sd(42)} | {sd(7)} | **{m:.1f}** | {m - base:+.1f} | {b('0-15')} | {b('15-30')} | {rel:.1f} | {dr:.1f} |")
