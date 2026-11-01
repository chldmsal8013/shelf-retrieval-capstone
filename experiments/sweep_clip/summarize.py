"""Table of all sweep results (600 episodes each; +-2pp standard error at ~60%)."""
import glob, re, os, sys
rows = []
for f in glob.glob(os.path.join((sys.argv[1] if len(sys.argv)>1 else os.path.dirname(os.path.abspath(__file__))), "*__model_*.txt")):
    t = open(f).read()
    it = int(re.search(r"model_(\d+)", f).group(1))
    g = lambda k: float(re.search(r"EVAL\s+([\d.]+)%\s+\(\s*\d+\)\s+" + k, t).group(1))
    rows.append((it, os.path.basename(f).split("__")[0][-20:], g("gear lifted"), g("lifted & grasp"), g("lifting reward fired \\(v2.1"),
                 g("lifting reward fired for"), float(re.search(r"steps per episode\s*:\s*([\d.]+)", t).group(1))))
print(f"{'iter':>5} {'run':20s} {'lifted':>6} {'now':>6} {'rew':>6} {'sus10':>6} {'liftsteps':>9}")
for r in sorted(rows):
    print(f"{r[0]:5d} {r[1]:20s} {r[2]:6.1f} {r[3]:6.1f} {r[4]:6.1f} {r[5]:6.1f} {r[6]:9.1f}")
