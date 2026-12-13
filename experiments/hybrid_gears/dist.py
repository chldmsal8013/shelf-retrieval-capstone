"""12-03 COPY of hybrid_ft/dist.py for any gear: cuRobo end states (hybrid_<gear>/record/train.pt) vs the states that gear's insertion
policy was trained on (gear_<gear>/record/switch_train.pt = its Reorient's hand-over states). Markdown on stdout.
usage: python dist.py <gear>"""
import os, sys, numpy as np, torch
E = os.path.expanduser("~/shelf_retrieval/experiments"); g = sys.argv[1]
H = torch.load(f"{E}/hybrid_{g}/record/train.pt", weights_only=False); B = torch.load(f"{E}/gear_{g}/record/switch_train.pt", weights_only=False)
J = ["shoulder pan", "shoulder lift", "elbow", "wrist 1", "wrist 2", "wrist 3"]
def feats(d, hyb):
    q = d["q"][:, :6].numpy(); qd = d["qd"][:, :6].numpy(); gg = d["gear"].numpy(); v = d["gear_vel"].numpy()
    xy = d["xy_mm"].numpy() if "xy_mm" in d else np.linalg.norm(gg[:, :2] - np.array([0.0, 0.62]), axis=1) * 1e3
    gq = d["gear_quat"]; tilt = d["tilt"].numpy() if "tilt" in d else torch.rad2deg(torch.acos((1 - 2 * (gq[:, 1] ** 2 + gq[:, 2] ** 2)).clamp(-1, 1))).numpy()
    f = {"gear z (m)": gg[:, 2], "gear xy to axle (mm)": xy, "gear tilt (deg)": tilt, "in-hand at the hand-off (deg)": d["inhand"].numpy()}
    for i, n in enumerate(J): f[f"{n} (rad)"] = q[:, i]
    f["finger joint"] = d["q"][:, 6].numpy(); f["gear speed (m/s)"] = np.linalg.norm(v[:, :3], axis=1); f["arm joint speed max (rad/s)"] = np.abs(qd).max(1)
    f["time left in the 12 s episode (s)"] = (600 - d["t"].numpy()) * 0.02
    return f
fh, fb = feats(H, True), feats(B, False); q = lambda x: np.percentile(x, [10, 50, 90])
print(f"### {g}: cuRobo end states vs the {g} insertion policy's training starts\n")
print(f"| quantity | cuRobo end p10 / p50 / p90 (n {len(H['q'])}) | {g} Reorient hand-over p10 / p50 / p90 (n {len(B['q'])}) | median shift / IQR |\n|---|---|---|---|")
for k in fh:
    a, b = q(fh[k]), q(fb[k]); iqr = np.subtract(*np.percentile(fb[k], [75, 25])) or 1e-9
    fmt = (lambda x: f"{x:.3f}") if abs(b[1]) < 10 else (lambda x: f"{x:.1f}")
    print(f"| {k} | {' / '.join(fmt(x) for x in a)} | {' / '.join(fmt(x) for x in b)} | {(a[1] - b[1]) / iqr:+.1f} |")
