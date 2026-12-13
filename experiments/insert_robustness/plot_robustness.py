"""Plots for robust_eval.py results (res_<gear>_s<seed>.json): per gear, success vs in-hand tilt and vs axle-position
error, scripted vs RL insertion; line = mean over seeds, bars = min..max over seeds. Also writes summary.md (table)."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
rows = [r for f in sorted(glob.glob(os.path.join(D, "fresh", "res1_*.json"))) for r in json.load(open(f))]  # one condition per process (see run_fresh.sh)
CK = {"medium": "model_325", "large": "model_3200", "small": "model_200"}
STY = {"scripted": dict(color="tab:blue", marker="o", label="scripted insertion"), "rl": dict(color="tab:red", marker="s", label="RL insertion")}

def series(gear, ctrl, axis):
    xs = [0, 10, 20, 30, 45, 60] if axis == "tilt" else [0, 1, 2, 3, 5]
    out = []
    for x in xs:
        if axis == "tilt": v = [r["success"] for r in rows if r["gear"] == gear and r["ctrl"] == ctrl and r["tilt"] == x and r["noise_mm"] == 0]
        else: v = [r["success"] for r in rows if r["gear"] == gear and r["ctrl"] == ctrl and r["tilt"] == 0 and r["noise_mm"] == x]
        out.append((x, 100 * np.mean(v) if v else np.nan, 100 * np.min(v) if v else np.nan, 100 * np.max(v) if v else np.nan, len(v)))
    return out

gears = [g for g in ("medium", "large", "small") if any(r["gear"] == g for r in rows)]
md = ["# Insertion robustness: success (%) per condition, mean of seeds (min–max)\n"]
for gear in gears:
    seeds = sorted({r["seed"] for r in rows if r["gear"] == gear})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for k, (axis, xl) in enumerate([("tilt", "in-hand gear tilt injected at start (deg)"), ("noise", "axle-position error (mm, fixed per episode, random direction)")]):
        for ctrl in ("scripted", "rl"):
            s = np.array([v[:4] for v in series(gear, ctrl, axis)], float)
            if np.all(np.isnan(s[:, 1])): continue
            ax[k].errorbar(s[:, 0], s[:, 1], yerr=[s[:, 1] - s[:, 2], s[:, 3] - s[:, 1]], capsize=3, lw=2, **STY[ctrl])
        ax[k].set_xlabel(xl); ax[k].grid(alpha=0.3); ax[k].set_ylim(-3, 103)
    ax[0].set_ylabel("seated (%)"); ax[0].legend(loc="lower left")
    fig.suptitle(f"{gear} gear: scripted vs RL insertion ({CK[gear]}), 256 envs x seeds {seeds}, own low-start env")
    fig.tight_layout(); fig.savefig(os.path.join(D, f"robustness_{gear}.png"), dpi=120); plt.close(fig)
    md.append(f"\n## {gear} ({CK[gear]}), seeds {seeds}\n\n| condition | scripted | RL |\n|---|---|---|")
    for axis, unit in (("tilt", "°"), ("noise", " mm")):
        S, Rr = series(gear, "scripted", axis), series(gear, "rl", axis)
        for a_, b_ in zip(S, Rr):
            f = lambda v: f"{v[1]:.1f} ({v[2]:.1f}–{v[3]:.1f})" if v[4] else "–"
            md.append(f"| {axis} {a_[0]:g}{unit} | {f(a_)} | {f(b_)} |")
open(os.path.join(D, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
