"""12-02 COPY of insert_bridge/merge_bridge.py for the cuRobo hybrid end states (hybrid_ft/record/rec_s9xxx.pt): train 9001-9010, test 9011-9012.
Keeps states with the gear still held at the bridge end (env grasp mask). inhand := in-hand angle at the carry hand-off (for the
eval bins; reset_held_from_states keeps it per episode), inhand_bridge := in-hand angle at the bridge end.
usage: python merge_bridge.py  (record/rec_s50xx.pt -> record/train.pt (seeds 5001-5014), record/test.pt (5015-5016))"""
import glob, os, torch, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "record")
def load(seeds):
    out = []
    for s in seeds:
        f = os.path.join(D, f"rec_s{s}.pt")
        if not os.path.exists(f): print("missing", f); continue
        d = torch.load(f, weights_only=False)
        if d: out.append(d)
    K = [k for k, v in out[0].items() if torch.is_tensor(v) and v.dim() >= 1 and k != "peg_xy"]
    m = {k: torch.cat([d[k] for d in out]) for k in K}
    m["seed"] = torch.cat([torch.full((len(d["q"]),), int(d["seed"])) for d in out])
    keep = m["held"].bool()
    n_all = len(keep); m = {k: v[keep] for k, v in m.items()}
    m["inhand_bridge"] = m["inhand"].clone(); m["inhand"] = m["inhand_handoff"].clone()
    m["joint_names"] = out[0]["joint_names"]
    return m, n_all
def q(x): return np.round(np.percentile(np.asarray(x, float), [10, 50, 90]), 3).tolist()
for name, seeds in (("train", range(9001, 9011)), ("test", range(9011, 9013))):
    m, n_all = load(seeds)
    ih = m["inhand"]; bins = [int(((ih >= lo) & (ih < hi)).sum()) for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181))]
    torch.save(m, os.path.join(D, f"{name}.pt"))
    print(f"{name}: {len(m['q'])} held of {n_all} bridge-end states | hand-off in-hand bins <=15/15-30/30-60/60+ {bins} | "
          f"gear z {q(m['gear'][:, 2])} xy mm {q(m['xy_mm'])} tilt {q(m['tilt'])} | in-hand at bridge end {q(m['inhand_bridge'])} | step {q(m['t'])}")
