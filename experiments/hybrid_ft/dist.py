"""12-02: cuRobo end states (hybrid_ft/record/train.pt) vs bridge-end states model_5700 was trained on (insert_bridge/record/train.pt).
Markdown on stdout: p10 / p50 / p90 per quantity, and the median shift in units of the bridge-end IQR."""
import math, os, numpy as np, torch
E = os.path.expanduser("~/shelf_retrieval/experiments")
H = torch.load(f"{E}/hybrid_ft/record/train.pt", weights_only=False); B = torch.load(f"{E}/insert_bridge/record/train.pt", weights_only=False)
LO = np.array([1.125, -0.888, -1.478, -1.105, -2.703, 5.138]); HI = np.array([1.707, -0.003, 0.002, -0.185, -0.819, 5.747])  # mdp/reorient.py core box
J = ["shoulder pan", "shoulder lift", "elbow", "wrist 1", "wrist 2", "wrist 3"]
def feats(d):
    q = d["q"][:, :6].numpy(); qd = d["qd"][:, :6].numpy(); g = d["gear"].numpy(); v = d["gear_vel"].numpy()
    f = {"gear x (m)": g[:, 0], "gear y (m)": g[:, 1], "gear z (m)": g[:, 2], "gear xy to axle (mm)": d["xy_mm"].numpy(), "gear tilt (deg)": d["tilt"].numpy(),
         "in-hand at the end (deg)": d["inhand_bridge"].numpy(), "in-hand at the hand-off (deg)": d["inhand"].numpy()}
    for i, n in enumerate(J): f[f"{n} (rad)"] = q[:, i]
    f["finger joint"] = d["q"][:, 6].numpy()
    f["gear speed (m/s)"] = np.linalg.norm(v[:, :3], axis=1); f["gear angular speed (rad/s)"] = np.linalg.norm(v[:, 3:], axis=1)
    f["arm joint speed max (rad/s)"] = np.abs(qd).max(1)
    f["time left in the 12 s episode (s)"] = (600 - d["t"].numpy()) * 0.02
    f["arm in the core box ±0.3 (%)"] = 100.0 * np.all((q >= LO - 0.3) & (q <= HI + 0.3), 1).astype(float)
    return f
fh, fb = feats(H), feats(B)
q = lambda x: np.percentile(x, [10, 50, 90])
print(f"| quantity | cuRobo end p10 / p50 / p90 (n {len(H['q'])}) | bridge end p10 / p50 / p90 (n {len(B['q'])}) | median shift / bridge IQR |")
print("|---|---|---|---|")
for k in fh:
    if k.endswith("(%)"):
        print(f"| {k} | {fh[k].mean():.1f} | {fb[k].mean():.1f} | |"); continue
    a, b = q(fh[k]), q(fb[k]); iqr = np.subtract(*np.percentile(fb[k], [75, 25])) or 1e-9
    fmt = (lambda x: f"{x:.3f}") if abs(b[1]) < 10 else (lambda x: f"{x:.1f}")
    print(f"| {k} | {' / '.join(fmt(x) for x in a)} | {' / '.join(fmt(x) for x in b)} | {(a[1] - b[1]) / iqr:+.1f} |")
