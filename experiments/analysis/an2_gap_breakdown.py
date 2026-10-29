import torch
d = torch.load("experiments/eval_dump_model999.pt"); X = d["data"]; C = {c: i for i, c in enumerate(d["cols"])}
T, N, _ = X.shape
def maxrun(m):
    best = run = 0
    for v in m.tolist():
        run = run + 1 if v else 0; best = max(best, run)
    return best
eps = []
for n in range(N):
    rs = (X[:, n, C["reset"]] > 0).nonzero().flatten().tolist()
    starts = [0] + rs
    for a, b in zip(starts[:-1], starts[1:]):       # completed episodes only: rows a..b-1 (b = first post-reset row)
        E = X[a + (1 if a in rs else 0):b, n]
        if len(E) < 5: continue
        eps.append(E)
print("completed episodes:", len(eps))
g = lambda E, c: E[:, C[c]]
rows = []
for E in eps:
    lifted = g(E, "gz") > .245; fr = (g(E, "fj") > .3) & (g(E, "fj") < .7)
    r = dict(
        lift_run=maxrun(lifted),
        base_any=bool((lifted & fr & (g(E, "dist") < .07)).any()),
        base_run=maxrun(lifted & fr & (g(E, "dist") < .07)),
        **{f"d{int(dd*100)}_run": maxrun(lifted & fr & (g(E, "dist") < dd)) for dd in (.08, .10, .12)},
        carried_run=maxrun(lifted & (g(E, "dist") < .10)),
        maxz=float(g(E, "gz").max()),
        final_lifted=bool(lifted[-5:].all()),
    )
    rows.append(r)
n = len(rows)
pct = lambda k: f"{100*sum(k(r) for r in rows)/n:5.1f}%"
print("base momentary (any step)              ", pct(lambda r: r["base_any"]))
print("base sustained (>=10, dist<0.07)       ", pct(lambda r: r["base_run"] >= 10))
for dd in (8, 10, 12):
    print(f"same but dist<0.{dd:02d}                    ", pct(lambda r, dd=dd: r[f"d{dd}_run"] >= 10))
print("gear lifted >= 10 consecutive steps    ", pct(lambda r: r["lift_run"] >= 10))
print("gear lifted >= 50 consecutive steps    ", pct(lambda r: r["lift_run"] >= 50))
print("gear still lifted at episode end       ", pct(lambda r: r["final_lifted"]))
gap = [r for r in rows if r["base_any"] and r["base_run"] < 10]
print(f"\nGAP episodes (momentary but not sustained): {len(gap)} ({100*len(gap)/n:.1f}%)")
import collections
cat = collections.Counter()
for r in gap:
    if r["d10_run"] >= 10: cat["held: sustained if dist<0.10 (threshold flicker)"] += 1
    elif r["lift_run"] >= 10 and r["carried_run"] >= 10: cat["carried near EE >=10 steps but finger out of 0.3-0.7"] += 1
    elif r["lift_run"] < 10: cat["gear airborne <10 steps (knock / bounce)"] += 1
    else: cat["gear lifted >=10 steps but away from EE (thrown / resting high)"] += 1
for k, v in cat.most_common(): print(f"  {v:4d} ({100*v/n:4.1f}% of all)  {k}")
# lift_run histogram for gap
print("  gap lift_run values:", sorted(r["lift_run"] for r in gap))
