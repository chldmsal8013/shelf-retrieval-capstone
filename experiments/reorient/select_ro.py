"""Reorient candidate choice (11-30): score = reorient success % on held-out hand-off states (eval_reorient.py), ties broken by the
lower median closest tilt of the failures. usage: select_ro.py top <n> | best <k...> | show <k...>"""
import glob, json, os, re, sys
D = os.path.join(os.environ.get("RO_OUT") or os.path.dirname(os.path.abspath(__file__)), "evals")  # 12-01: RO_OUT (V3)
def load(k, s):
    f = os.path.join(D, f"ev_{k}_s{s}.json"); return json.load(open(f)) if os.path.exists(f) else None
def score(r): return r["success"] - 1e-3 * ((r["fail_min_tilt"] or [0, 0, 0])[1] or 0)
mode, args = sys.argv[1], sys.argv[2:]
if mode == "top":
    r = {int(re.search(r"ev_(\d+)_s42", f).group(1)): score(json.load(open(f))) for f in glob.glob(os.path.join(D, "ev_*_s42.json")) if re.search(r"ev_\d+_s42", f)}
    print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:int(args[0])]))
elif mode == "best":
    m = {k: sum(score(load(k, s)) for s in (42, 7, 123)) / 3 for k in args if all(load(k, s) for s in (42, 7, 123))}
    print(max(m, key=m.get))
else:
    for k in args:
        print(k, {s: (r["success"], (r["at_success"]["tilt"] or [None] * 3)[1], (r["at_success"]["xy_mm"] or [None] * 3)[1], r["drop"], r["slip"],
                      {b: v["success"] for b, v in r["bins"].items()}) for s in (42, 7, 123, 1001, 2002) if (r := load(k, s))})
