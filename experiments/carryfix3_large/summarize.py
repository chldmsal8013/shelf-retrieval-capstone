"""Table of the pipeline evals in <dir> (default evals/; also pregrasp/) with metrics() from monitor.py, + means per tag over the listed seeds.
usage: python summarize.py [dir] [seeds, comma separated, default 42,7,123]"""
import glob, os, re, sys, importlib.util
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(D, "monitor.py")).read().split('if __name__ == "__main__":')[0]
src = src.replace("PID, TRAIN_LOG, RUN_NAME, MAX_H = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])", "PID=0").replace('PROG = open(os.path.join(OUT, "progress.log"), "a")', "")
ns = {}; exec(compile(src, "monitor.py", "exec"), ns)
K = ["grasp", "lifted", "ho", "le15", "le15_all", "reach", "seated", "drop", "blow", "wall", "grasp_tilt", "grasp_le15"]
rows = {}
SUB = sys.argv[1] if len(sys.argv) > 1 else "evals"; SEEDS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "42,7,123").split(",")]
for pt in sorted(glob.glob(os.path.join(D, SUB, "eval_*_s*.pt"))):
    k, s = re.search(r"eval_(.+)_s(\d+)\.pt", pt).groups()
    try: rows.setdefault(k, {})[int(s)] = ns["metrics"](pt, open(pt[:-3] + ".out", errors="ignore").read())
    except Exception as e: print("skip", pt, e)
hdr = "| ckpt | seeds | grasp | lifted | hand-off | ≤15° of hand-offs | ≤15° of all | reach 3 cm | **seated** | drop | blowup | wall push | grasp tilt p50 | grasp ≤15° |"
print(hdr); print("|" + "---|" * 14)
for k in sorted(rows, key=lambda x: (not x.isdigit(), x.zfill(8))):
    for s, r in sorted(rows[k].items()):
        if s not in SEEDS: continue
        print(f"| {k} | {s} | " + " | ".join(f"{r[x]:.1f}" for x in K) + " |")
    sel = [rows[k][s] for s in SEEDS if s in rows[k]]
    if len(sel) == len(SEEDS) and len(SEEDS) > 1:
        m = {x: np.mean([r[x] for r in sel]) for x in K}
        print(f"| **{k}** | **mean {'/'.join(map(str, SEEDS))}** | " + " | ".join((f"**{m[x]:.1f}**" if x == "seated" else f"{m[x]:.1f}") for x in K) + " |")
