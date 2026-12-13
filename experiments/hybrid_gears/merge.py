"""12-03 COPY of hybrid_ft/merge_hyb.py for any gear: <dir>/rec_s9001..9010 -> <dir>/train.pt, rec_s9011..9012 -> <dir>/test.pt
(held gears at the end of the cuRobo path + settle; inhand := in-hand at the carry hand-off, inhand_bridge := at the path end).
usage: python merge.py <record dir>"""
import os, sys, torch, numpy as np
D = sys.argv[1]
def load(seeds):
    out = [torch.load(f, weights_only=False) for s in seeds if os.path.exists(f := os.path.join(D, f"rec_s{s}.pt"))]; out = [d for d in out if d]
    K = [k for k, v in out[0].items() if torch.is_tensor(v) and v.dim() >= 1 and k != "peg_xy"]
    m = {k: torch.cat([d[k] for d in out]) for k in K}; m["seed"] = torch.cat([torch.full((len(d["q"]),), int(d["seed"])) for d in out])
    keep = m["held"].bool(); n_all = len(keep); m = {k: v[keep] for k, v in m.items()}
    m["inhand_bridge"] = m["inhand"].clone(); m["inhand"] = m["inhand_handoff"].clone(); m["joint_names"] = out[0]["joint_names"]
    return m, n_all
q = lambda x: np.round(np.percentile(np.asarray(x, float), [10, 50, 90]), 3).tolist()
for name, seeds in (("train", range(9001, 9011)), ("test", range(9011, 9013))):
    m, n_all = load(seeds); ih = m["inhand"]
    torch.save(m, os.path.join(D, f"{name}.pt"))
    print(f"{D} {name}: {len(m['q'])} held of {n_all} cuRobo-end states | in-hand bins {[int(((ih >= lo) & (ih < hi)).sum()) for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181))]} | "
          f"gear z {q(m['gear'][:, 2])} xy mm {q(m['xy_mm'])} tilt {q(m['tilt'])} | step {q(m['t'])}")
