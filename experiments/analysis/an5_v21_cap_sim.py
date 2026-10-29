"""Simulate the exact v2.1 gate (streak counted WITHOUT the lift condition, lifting = mask & lifted)
with different streak caps, on the model_999 dump."""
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
eps = []
for n in range(N):
    rs = (X[:, n, C["reset"]] > 0).nonzero().flatten().tolist()
    for a, b in zip([0] + rs, rs):
        E = X[a + (1 if a in rs else 0):b, n]
        if len(E) >= 5: eps.append(E)
g = lambda E, c: E[:, C[c]]
def gate(now, n=10, leak=2, cap=None):
    s = 0; out = []
    for v in now.tolist():
        s = s + 1 if v else max(0, s - leak)
        if cap is not None: s = min(s, cap)
        out.append(bool(v) and s >= n)
    return torch.tensor(out)
print(f"{'variant':44s} {'lift rew/ep':>11s} {'short-lift share':>16s} {'long-hold paid':>15s} {'hold rew/ep':>11s}")
variants = [("v2 (old: |fvel|<2, d<.07, no streak)", None)] + [(f"v2.1 n=10 leak=2 cap={c}", c) for c in (None, 10, 15, 20, 30)]
for name, cap in variants:
    tot = short = paid = held = hold_tot = 0.0
    for E in eps:
        fr = (g(E, "fj") > .3) & (g(E, "fj") < .7); lifted = g(E, "gz") > .245
        if cap is None and name.startswith("v2 "):
            m = fr & (g(E, "fvel").abs() < 2) & (g(E, "dist") < .07)
        else:
            m = gate(fr & (g(E, "dist") < .10), cap=cap)
        r = (m & lifted).float(); lr = runlen(lifted)
        tot += float(r.sum()); short += float(r[lr < 10].sum()); hold_tot += float(m.float().sum())
        long = lr >= 30; held += int(long.sum()); paid += float(r[long].sum())
    print(f"{name:44s} {tot/len(eps):11.1f} {100*short/max(tot,1e-9):15.1f}% {100*paid/held:14.1f}% {hold_tot/len(eps):11.1f}")

print("\n--- separate streak for the lifting term: streak over (grasp_now & lifted) ---")
for cap in (None, 10, 20, 30):
    tot = short = paid = held = 0.0
    for E in eps:
        fr = (g(E, "fj") > .3) & (g(E, "fj") < .7); lifted = g(E, "gz") > .245
        r = gate(fr & (g(E, "dist") < .10) & lifted, cap=cap).float(); lr = runlen(lifted)
        tot += float(r.sum()); short += float(r[lr < 10].sum())
        long = lr >= 30; held += int(long.sum()); paid += float(r[long].sum())
    print(f"{'v2.1 lift-streak n=10 leak=2 cap=' + str(cap):44s} {tot/len(eps):11.1f} {100*short/max(tot,1e-9):15.1f}% {100*paid/held:14.1f}%")
