"""Per env and seed: episode outcome of the first episode (fresh scene, = how the reported evals ran) vs later episodes
(auto-reset as in training), and later episodes split by how the previous episode in that env ended (gear still in the
fingers or not). Writes outcomes.md."""
import glob, os, re
import numpy as np, torch

D = os.path.dirname(os.path.abspath(__file__))
rows = ["| env | seed | episodes fresh / later | metric | fresh | later | later, prev. ended with gear in fingers | later, other | later starts with gear > 2° off at step 3 (fresh / later) |",
        "|---|---|---|---|---|---|---|---|---|"]
for f in sorted(glob.glob(os.path.join(D, "runs", "*_s*.pt"))):
    name = os.path.basename(f)[:-3]
    if not re.match(r"(carryfix|ins|early)_", name): continue
    d = torch.load(f, weights_only=False); oc = d["outcome"]; pe = d["prev_end"]
    ep = oc["ep"].numpy(); env = oc["env"].numpy()
    # previous-end info is keyed by (episode index of the new episode, env)
    prev_held = {(int(a), int(b)): bool(h) for a, b, h in zip(pe["ep"], pe["env"], pe["held"])}
    ph = np.array([prev_held.get((int(a), int(b)), False) for a, b in zip(ep, env)])
    metric = "success" if d["held"] else "reach"
    v = oc[metric].numpy().astype(float); f0, fl = ep == 0, ep >= 1
    R = d["rec"][3]; rep = R["ep"].numpy(); ang = (R["ih"] if d["held"] else R["tl"]).numpy()
    pc = lambda m: f"{100 * v[m].mean():.1f}% ({m.sum()})" if m.sum() else "–"
    rows.append(f"| {name.rsplit('_s', 1)[0]} | {d['seed']} | {f0.sum()} / {fl.sum()} | {metric} | {pc(f0)} | {pc(fl)} | {pc(fl & ph)} | {pc(fl & ~ph)} | "
                f"{100 * (ang[rep == 0] > 2).mean():.1f}% / {100 * (ang[rep >= 1] > 2).mean():.1f}% |")
    if not d["held"]:
        lv = oc["lifted"].numpy().astype(float)
        rows.append(f"| | | | lifted | {100 * lv[f0].mean():.1f}% | {100 * lv[fl].mean():.1f}% | {100 * lv[fl & ph].mean() if (fl & ph).any() else float('nan'):.1f}% | {100 * lv[fl & ~ph].mean() if (fl & ~ph).any() else float('nan'):.1f}% | |")
open(os.path.join(D, "outcomes.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
