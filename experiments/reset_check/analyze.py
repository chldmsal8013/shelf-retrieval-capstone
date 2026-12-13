"""Summarise reset_check runs: start state of later episodes vs episode 0 (fresh scene)."""
import sys, torch, numpy as np
def q(x, ps=(50, 90, 99, 100)): x = np.asarray(x, float); return "/".join(f"{np.percentile(x, p):.2f}" for p in ps) if len(x) else "-"
for f in sys.argv[1:]:
    d = torch.load(f, weights_only=False); print("\n==", f, d["task"].split("-V0")[0].split("ShelfRetrieval-")[-1], "seed", d["seed"], "held", d["held"])
    for k, R in d["rec"].items():
        ep = R["ep"].numpy(); f0 = ep == 0; fl = ep >= 1
        if f0.sum() == 0 or fl.sum() == 0: continue
        gq = R["gq"].numpy(); lo = R["lo"].numpy()
        ref_gq = np.median(gq[f0], 0); ref_lo = np.median(lo[f0], 0)
        dgq = np.abs(gq - ref_gq).max(1); dlo = np.linalg.norm(lo - ref_lo, axis=-1).max(1)
        print(f" k={k}: n fresh {f0.sum()} later {fl.sum()}")
        print(f"   gripper joint max dev (rad) p50/90/99/max  fresh {q(dgq[f0])} | later {q(dgq[fl])}")
        print(f"   gripper link offset max dev (mm)           fresh {q(dlo[f0])} | later {q(dlo[fl])}")
        print(f"   gripper joint |vel| max                     fresh {q(R['gv'].numpy()[f0])} | later {q(R['gv'].numpy()[fl])}")
        key = "ih" if d["held"] else "tl"
        print(f"   gear {'in-hand angle' if d['held'] else 'tilt'} (deg)                   fresh {q(R[key].numpy()[f0])} | later {q(R[key].numpy()[fl])}")
        print(f"   gear-EE dist (mm)                           fresh {q(R['gd'].numpy()[f0])} | later {q(R['gd'].numpy()[fl])}")
        print(f"   gear speed (m/s)                            fresh {q(R['gs'].numpy()[f0])} | later {q(R['gs'].numpy()[fl])}")
