"""12-01: merge the reorient hand-over states (record/rec_s60xx.pt, pipe_reorient.py RECORD_SWITCH) with the bridge-end states.
Keeps states with the gear held at the switch (env grasp mask and within RO_DROP_M of the EE). inhand := in-hand angle at the
carry hand-off (as merge_bridge.py, for the eval bins), inhand_switch := in-hand angle at the switch. src: 0 bridge end, 1 reorient.
-> record/ro_train.pt (6001-6014), record/ro_test.pt (6015-6016, held out), record/mix_train.pt = bridge train.pt + ro_train.pt."""
import os, torch, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "record")
B = os.path.expanduser("~/shelf_retrieval/experiments/insert_bridge/record/train.pt")
K = ("q", "qd", "gear", "gear_quat", "gear_vel", "ee", "ee_quat", "inhand", "tilt", "xy_mm", "t")
def load(seeds):
    out = [torch.load(os.path.join(D, f"rec_s{s}.pt"), weights_only=False) for s in seeds if os.path.exists(os.path.join(D, f"rec_s{s}.pt"))]
    out = [d for d in out if d]
    m = {k: torch.cat([d[k] for d in out]) for k in list(K) + ["inhand_handoff", "held", "ro_ok"]}
    m["seed"] = torch.cat([torch.full((len(d["q"]),), int(d["seed"])) for d in out])
    keep = m["held"].bool(); n = len(keep); m = {k: v[keep] for k, v in m.items()}
    m["inhand_switch"] = m["inhand"].clone(); m["inhand"] = m["inhand_handoff"].clone(); m["src"] = torch.ones(len(m["q"]), dtype=torch.long)
    m["joint_names"] = out[0]["joint_names"]
    return m, n
q = lambda x: np.round(np.percentile(np.asarray(x, float), [10, 50, 90]), 3).tolist()
bins = lambda ih: [int(((ih >= lo) & (ih < hi)).sum()) for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181))]
for name, seeds in (("ro_train", range(6001, 6015)), ("ro_test", range(6015, 6017))):
    m, n = load(seeds); torch.save(m, os.path.join(D, f"{name}.pt"))
    print(f"{name}: {len(m['q'])} held of {n} | V3 success {int(m['ro_ok'].sum())} | in-hand bins {bins(m['inhand'])} | gear z {q(m['gear'][:, 2])} "
          f"xy mm {q(m['xy_mm'])} tilt {q(m['tilt'])} | wrist3 {q(m['q'][:, 5])} lift {q(m['q'][:, 1])}")
    if name == "ro_train": R = m
b = torch.load(B, weights_only=False); b["src"] = torch.zeros(len(b["q"]), dtype=torch.long)
mix = {k: torch.cat([b[k].float() if b[k].is_floating_point() else b[k], R[k].float() if R[k].is_floating_point() else R[k]]) for k in list(K) + ["src"]}
mix["joint_names"] = b["joint_names"]
torch.save(mix, os.path.join(D, "mix_train.pt"))
print(f"mix_train: {len(mix['q'])} = bridge {len(b['q'])} + reorient {len(R['q'])}")
