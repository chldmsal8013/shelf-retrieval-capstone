"""Split an eval_gaplog dump into episodes and classify why momentary grasps do not become sustained.
Usage: python an9_gap_episodes.py <gaplog.pt> [--save eps.pt]"""
import sys, torch
D = torch.load(sys.argv[1]); X = D["data"].float(); C = {k: i for i, k in enumerate(D["cols"])}
T, N, _ = X.shape
LIFT, SUS = 0.245, 10
eps = []
for e in range(N):
    r = (X[:, e, C["reset"]] > 0).nonzero().flatten().tolist()
    bounds = [0] + r + [T]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a: continue
        complete = b < T                      # ended by a reset we saw
        if a == 0 and X[0, e, C["ep_len"]] > 3: continue   # partial first segment
        if not complete: continue
        S = X[a:b, e]
        eps.append(S)
print(f"complete episodes: {len(eps)}")
def runs(m):
    """list of (start, length) of True runs"""
    out, s = [], None
    for i, v in enumerate(m.tolist() + [False]):
        if v and s is None: s = i
        if not v and s is not None: out.append((s, i - s)); s = None
    return out
rows = []
for S in eps:
    g = lambda k: S[:, C[k]]
    L = len(S); lifted = g("gz") > LIFT; now = g("now") > 0; rew = g("rew") > 0
    rr = runs(rew); sus = any(l >= SUS for _, l in rr)
    d = dict(L=L, x0=float(g("gx")[0] - 0.75), y0=float(g("gy")[0]), yaw0=float(g("gyaw")[0]),
             lifted=bool(lifted.any()), now=bool(now.any()), sus=sus, timeout=L >= 249,
             t_grasp=int((g("grasp") > 0).nonzero()[0]) if (g("grasp") > 0).any() else -1,
             t_lift=int(lifted.nonzero()[0]) if lifted.any() else -1,
             t_now=int(now.nonzero()[0]) if now.any() else -1,
             t_sus=next((s + SUS - 1 for s, l in rr if l >= SUS), -1),
             maxz=float(g("gz").max()), end_z=float(g("gz")[-1]), end_dist=float(g("dist")[-1]))
    rows.append((d, S))
if "--save" in sys.argv:
    torch.save({"rows": rows, "cols": D["cols"]}, sys.argv[sys.argv.index("--save") + 1])
n = len(rows); f = lambda c: sum(1 for d, _ in rows if c(d))
print(f"lifted {100*f(lambda d:d['lifted'])/n:.1f}%  now {100*f(lambda d:d['now'])/n:.1f}%  sustained {100*f(lambda d:d['sus'])/n:.1f}%")
