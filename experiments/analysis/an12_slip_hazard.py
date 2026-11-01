"""Per-step slip hazard while the lifted gear is in hand, binned by EE accel / finger angle / gear-EE dist.
slip at step t = gear in hand at t (lifted & dist<0.10) and separated (dist>0.15) within the next 5 steps.
Usage: python an12_slip_hazard.py <eps.pt>"""
import sys, torch
R = torch.load(sys.argv[1]); rows = R["rows"]; C = {k: i for i, k in enumerate(R["cols"])}
dt = 0.02
A, FJ, DI, V, Y = [], [], [], [], []
for d, S in rows:
    g = lambda c: S[:, C[c]]
    ee = torch.stack([g("ex"), g("ey"), g("ez")], 1)
    # 3-step smoothing before differencing (positions are logged in half precision)
    k = torch.ones(1, 1, 3) / 3
    es = torch.nn.functional.conv1d(ee.T.unsqueeze(1), k, padding=1).squeeze(1).T
    v = torch.zeros_like(es); v[1:] = (es[1:] - es[:-1]) / dt
    a = torch.zeros_like(es); a[1:] = (v[1:] - v[:-1]) / dt
    inhand = (g("gz") > 0.245) & (g("dist") < 0.10)
    sep = g("dist") > 0.15
    for t in range(2, len(S) - 6):
        if not inhand[t]:
            continue
        A.append(float(a[t - 1:t + 2].norm(dim=1).max())); V.append(float(v[t].norm()))
        FJ.append(float(g("fj")[t])); DI.append(float(g("dist")[t])); Y.append(bool(sep[t + 1:t + 6].any()))
A, FJ, DI, V, Y = map(torch.tensor, (A, FJ, DI, V, Y))
Y = Y.float()
print(f"in-hand steps {len(Y)}, base slip rate (separate within 5 steps) {100*Y.mean():.2f}%")
def bins(x, edges, name):
    print(f"-- by {name}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() > 50:
            print(f"   [{lo:6.2f},{hi:6.2f}) n={int(m.sum()):6d} share {100*m.float().mean():5.1f}%  slip {100*Y[m].mean():5.2f}%")
bins(A, [0, 2, 5, 10, 20, 40, 80, 1e9], "EE accel |a| [m/s2] (max over t-1..t+1)")
bins(V, [0, 0.05, 0.1, 0.25, 0.5, 1.0, 1e9], "EE speed [m/s]")
bins(FJ, [0.3, 0.42, 0.46, 0.50, 0.55, 0.60, 0.70], "finger joint")
bins(DI, [0, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10], "gear-EE dist [m]")
# joint: high accel x shallow grip
hi_a, hi_f = A >= 20, FJ >= 0.50
for a_, f_ in [(False, False), (False, True), (True, False), (True, True)]:
    m = (hi_a == a_) & (hi_f == f_)
    print(f"   accel>=20:{a_!s:5s} finger>=0.50:{f_!s:5s} n={int(m.sum()):6d} slip {100*Y[m].mean():5.2f}%")
