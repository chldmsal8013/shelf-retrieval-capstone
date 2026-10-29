import torch
d = torch.load("experiments/eval_dump_model999.pt"); X = d["data"]; C = {c: i for i, c in enumerate(d["cols"])}
T, N, _ = X.shape
def runlen(m):
    L = [0] * len(m); i = 0; m = m.tolist()
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]: j += 1
            for k in range(i, j): L[k] = j - i
            i = j
        else: i += 1
    return torch.tensor(L)
def streak_gate(cond, n, decay=None):
    """per-step output of a streak counter: +1 on cond, reset to 0 (or minus `decay`) otherwise."""
    out = []; s = 0
    for v in cond.tolist():
        s = s + 1 if v else (0 if decay is None else max(0, s - decay))
        out.append(s)
    return torch.tensor(out)
eps = []
for n in range(N):
    rs = (X[:, n, C["reset"]] > 0).nonzero().flatten().tolist()
    for a, b in zip([0] + rs, rs):
        E = X[a + (1 if a in rs else 0):b, n]
        if len(E) >= 5: eps.append(E)
defs = {}
def add(name, f): defs[name] = f
g = lambda E, c: E[:, C[c]]
fr = lambda E: (g(E, "fj") > .3) & (g(E, "fj") < .7)
lifted = lambda E: g(E, "gz") > .245
add("R0 current reward (|fvel|<2, d<.07)", lambda E: (lifted(E) & fr(E) & (g(E, "fvel").abs() < 2) & (g(E, "dist") < .07)).float())
add("base (no fvel, d<.07)", lambda E: (lifted(E) & fr(E) & (g(E, "dist") < .07)).float())
add("base d<.10", lambda E: (lifted(E) & fr(E) & (g(E, "dist") < .10)).float())
for n_ in (3, 5, 10):
    add(f"C: streak>={n_}, d<.10, hard reset", lambda E, n_=n_: (streak_gate(lifted(E) & fr(E) & (g(E, "dist") < .10), None if False else n_ * 0 + 10**9) * 0 + (streak_gate(lifted(E) & fr(E) & (g(E, "dist") < .10), n_) >= n_)).float())
for n_ in (5, 10):
    add(f"C: streak>={n_}, d<.10, leaky(-2)", lambda E, n_=n_: (streak_gate(lifted(E) & fr(E) & (g(E, "dist") < .10), n_, decay=2) >= n_).float() * (lifted(E) & fr(E) & (g(E, "dist") < .10)).float())
add("C: ramp min(streak/5,1), d<.10", lambda E: torch.clamp(streak_gate(lifted(E) & fr(E) & (g(E, "dist") < .10), 5).float() / 5, 0, 1))
print(f"{'definition':40s} {'reward/ep':>9s} {'short-lift share':>16s} {'long-hold steps paid':>21s}")
for name, f in defs.items():
    tot = short = 0.0; paid = held = 0
    for E in eps:
        r = f(E); lr = runlen(lifted(E))
        tot += float(r.sum()); short += float(r[lr < 10].sum())
        long = lr >= 30; held += int(long.sum()); paid += float(r[long].sum())
    print(f"{name:40s} {tot/len(eps):9.1f} {100*short/max(tot,1e-9):15.1f}% {100*paid/held:20.1f}%")
print("short-lift share = % of this term's reward paid on steps where the gear's airborne run is < 10 steps (knock/bounce)")
print("long-hold steps paid = % of steps inside a >=30-step lift that receive reward (higher = less signal lost on real holds)")
