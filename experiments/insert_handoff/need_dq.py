"""Step 2 design check: how far must the arm move from each recorded hand-off state to put the gear upright on the axle?
Offline (numpy, ur5_fk): keep the grasp (gear axis and centre fixed in the EE frame, as the bridge assumes), rotate the EE by
the smallest rotation that makes the gear axis vertical, move the gear root to (axle xy, z 0.333) = the release band, and
solve full-pose DLS IK from the hand-off joints (40 interpolated steps). Reports |dq| per arm joint for
  R: relative to the episode start (q_goal - q_start)   and   A: relative to the fixed upright offset (q_goal - offset),
overall and per in-hand angle bin. usage: python need_dq.py rec_*.pt"""
import sys, glob, os, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/shelf_retrieval/scripts/pipeline")); from ur5_fk import fk_ee
OFF = np.array([1.3919, -0.2154, -1.1039, -0.2603, -1.5652, 5.7379])  # PLACE_LARGE_ARM_OFFSET (upright large gear over (0, 0.62))
AXLE = np.array([0.0, 0.62, 0.333])
def zax(q):
    w, x, y, z = q; return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
def resid9(q):
    p, R = fk_ee(q); return np.r_[p, R[:, 0], R[:, 2]]
def ik(q, p, R, it=8, lam=0.02):
    q = q.copy(); tgt = np.r_[p, R[:, 0], R[:, 2]]
    for _ in range(it):
        r = resid9(q); e = tgt - r
        if np.linalg.norm(e) < 1e-7: break
        J = np.zeros((9, 6))
        for j in range(6):
            d = np.zeros(6); d[j] = 1e-5; J[:, j] = (resid9(q + d) - r) / 1e-5
        q += J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(9), e)
    return q, np.linalg.norm(tgt - resid9(q))
def rot(k, th):
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
files = sorted(sum([glob.glob(a) for a in sys.argv[1:]], []))
D = [torch.load(f, weights_only=False) for f in files]; D = [d for d in D if d]
q_all = torch.cat([d["q"] for d in D]).numpy()[:, :6]; g = torch.cat([d["gear"] for d in D]).numpy(); gq = torch.cat([d["gear_quat"] for d in D]).numpy()
inh = torch.cat([d["inhand"] for d in D]).numpy(); tl = torch.cat([d["tilt"] for d in D]).numpy()
N = len(q_all); print("states", N, "from", len(D), "files | in-hand p10/50/90", np.percentile(inh, [10, 50, 90]).round(1), "| gear world tilt p10/50/90", np.percentile(tl, [10, 50, 90]).round(1),
                      "| gear z p10/50/90", np.percentile(g[:, 2], [10, 50, 90]).round(3))
rng = np.random.default_rng(0); idx = rng.choice(N, min(N, 600), replace=False)
dR, dA, ok, bins = [], [], [], []
for i in idx:
    q0 = q_all[i]; pe, Re = fk_ee(q0); gz = zax(gq[i]); U = Re.T @ gz; OE = Re.T @ (g[i] - pe)
    ang = np.arccos(np.clip(gz[2], -1, 1)); k = np.cross(gz, [0, 0, 1.0]); kn = np.linalg.norm(k)
    Rg = rot(k / kn, ang) @ Re if kn > 1e-8 else Re
    q = q0.copy(); res = 0
    for s in range(1, 41):
        f = s / 40; Rs = rot(k / kn, ang * f) @ Re if kn > 1e-8 else Re
        gs = g[i] + (AXLE - g[i]) * f; q, res = ik(q, gs - Rs @ OE, Rs)
    dR.append(q - q0); dA.append(q - OFF); ok.append(res < 1e-3); bins.append(inh[i])
dR, dA, ok, bins = np.abs(np.array(dR)), np.abs(np.array(dA)), np.array(ok), np.array(bins)
J = ["pan", "lift", "elbow", "w1", "w2", "w3"]
print(f"IK solved {ok.mean() * 100:.1f}% of {len(ok)}")
for name, d in (("R (from start)", dR), ("A (from fixed offset)", dA)):
    print(name, "| p50:", dict(zip(J, np.percentile(d[ok], 50, 0).round(3))), "| p95:", dict(zip(J, np.percentile(d[ok], 95, 0).round(3))), "| max-joint p95", np.percentile(d[ok].max(1), 95).round(3))
for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181)):
    m = ok & (bins >= lo) & (bins < hi)
    if m.any(): print(f"  in-hand {lo}-{hi}: n {m.sum()} | max-joint |dq| p50/p95  R {np.percentile(dR[m].max(1), 50):.3f}/{np.percentile(dR[m].max(1), 95):.3f}  A {np.percentile(dA[m].max(1), 50):.3f}/{np.percentile(dA[m].max(1), 95):.3f}")
