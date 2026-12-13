"""Table of all pipeline evals in evals/ (metrics() from monitor.py) + 3-seed means per checkpoint."""
import glob, os, re, sys, importlib.util
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(D, "monitor.py")).read().split('if __name__ == "__main__":')[0]
src = src.replace("PID, TRAIN_LOG, RUN_NAME, MAX_H = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])", "PID=0").replace('PROG = open(os.path.join(OUT, "progress.log"), "a")', "")
ns = {}; exec(compile(src, "monitor.py", "exec"), ns)
K = ["grasp", "lifted", "ho", "le15", "le15_all", "reach", "seated", "drop", "blow", "wall", "grasp_tilt", "grasp_le15"]
rows = {}
for pt in sorted(glob.glob(os.path.join(D, "evals", "eval_*_s*.pt"))):
    k, s = re.search(r"eval_(\d+)_s(\d+)\.pt", pt).groups()
    try: rows.setdefault(int(k), {})[int(s)] = ns["metrics"](pt, open(pt[:-3] + ".out", errors="ignore").read())
    except Exception as e: print("skip", pt, e)
hdr = "| ckpt | seeds | grasp | lifted | hand-off | ≤15° of hand-offs | ≤15° of all | reach 3 cm | **seated** | drop | blowup | wall push | grasp tilt p50 | grasp ≤15° |"
print(hdr); print("|" + "---|" * 14)
for k in sorted(rows):
    for s, r in sorted(rows[k].items()):
        print(f"| {k} | {s} | " + " | ".join(f"{r[x]:.1f}" for x in K) + " |")
    if len(rows[k]) >= 3:
        m = {x: np.mean([r[x] for r in rows[k].values()]) for x in K}
        print(f"| **{k}** | **mean {len(rows[k])}** | " + " | ".join((f"**{m[x]:.1f}**" if x == "seated" else f"{m[x]:.1f}") for x in K) + " |")
