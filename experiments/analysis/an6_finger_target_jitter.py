"""Is the finger chatter commanded by the policy (target jumps) or physical (target steady, finger oscillates)?"""
import torch
d = torch.load("experiments/eval_dump_model999.pt"); X = d["data"]; C = {c: i for i, c in enumerate(d["cols"])}
g = lambda c: X[:, :, C[c]]
fj = g("fj"); tgt = g("err") + fj                       # joint_pos_target of finger_joint
ok = (g("reset")[1:] == 0) & (g("ep_len")[1:] > 2)
hold = ((fj > .3) & (fj < .7) & (g("dist") < .10) & (g("gz") > .245))[1:] & ok
free = ((g("dist") > .15))[1:] & ok
dtgt = (tgt[1:] - tgt[:-1]).abs(); dfj = (fj[1:] - fj[:-1]).abs()
q = lambda x: "/".join(f"{v:.3f}" for v in torch.quantile(x, torch.tensor([.05, .5, .95])).tolist())
for name, m in (("hold (gear lifted in hand)", hold), ("free (gear > 0.15 m away)", free)):
    print(f"{name:28s} n={int(m.sum()):6d}")
    print(f"   |target change| per step p5/50/95 = {q(dtgt[m])}")
    print(f"   |finger change| per step p5/50/95 = {q(dfj[m])}")
    print(f"   |target - pos|           p5/50/95 = {q((tgt - fj)[1:][m].abs())}")
    print(f"   target value             p5/50/95 = {q(tgt[1:][m])}")
# correlation of finger motion with target motion while holding
a = (tgt[1:] - tgt[:-1])[hold]; b = (fj[1:] - fj[:-1])[hold]
print("corr(delta target, delta finger) while holding:", round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 3))
# example time series
n = int(hold.any(0).nonzero()[1]); t0 = int(hold[:, n].nonzero()[5])
print(f"example env {n}:")
for t in range(t0, t0 + 12):
    print(f"  t{t:4d} target={tgt[t, n]:.3f} finger={fj[t, n]:.3f} fvel={g('fvel')[t, n]:+6.2f} gz={g('gz')[t, n]:.3f}")
