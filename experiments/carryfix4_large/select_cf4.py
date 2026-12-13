"""Candidate / model choice for CarryFix4 (11-30). Score = 'good hand-offs': hand-off rate x share of hand-offs with in-hand angle
<= 30 deg (% of all envs). Why: end to end, hand-offs at <= 30 deg seat 91-97 % with the scripted insertion and 59-80 % with RL
insertion, 30-60 deg 27-33 %, 60+ deg 4-20 % (experiments/insert_bridge/compare_e2e.md), so this is what the grasp fix should raise.
usage: python select_cf4.py top <n>        -> the n best checkpoints on seed 42 (evals/ev_<k>_s42.json), excluding k < first eval
       python select_cf4.py best <k...>    -> the best mean over seeds 42 / 7 / 123
       python select_cf4.py show <k...>    -> table over all seeds found"""
import glob, json, os, re, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals")
def score(r): b = r["inhand_handoff_bins_of_handoff"] or {}; return r["handoff"] * (b.get("0-15", 0) + b.get("15-30", 0)) / 100
def load(k, s):
    f = os.path.join(D, f"ev_{k}_s{s}.json"); return json.load(open(f)) if os.path.exists(f) else None
mode, args = sys.argv[1], sys.argv[2:]
if mode == "top":
    r = {int(re.search(r"ev_(\d+)_s42", f).group(1)): score(json.load(open(f))) for f in glob.glob(os.path.join(D, "ev_*_s42.json")) if re.search(r"ev_\d+_s42", f)}
    print(" ".join(str(k) for k, _ in sorted(r.items(), key=lambda x: -x[1])[:int(args[0])]))
elif mode == "best":
    m = {k: sum(score(load(k, s)) for s in (42, 7, 123)) / 3 for k in args if all(load(k, s) for s in (42, 7, 123))}
    print(max(m, key=m.get))
else:
    for k in args:
        rows = {s: load(k, s) for s in (42, 7, 123, 1001, 2002)}
        print(k, {s: (round(score(r), 1), r["handoff"], r["inhand_handoff_bins_of_handoff"], (r["push_mm_lifted_p10_50_90"] or [None] * 3)[1],
                      (r["inhand_lift_p10_50_90"] or [None] * 3)[1], r["inhand_lift_le15_of_lifted"], r["drop"]) for s, r in rows.items() if r})
