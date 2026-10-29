import torch
d = torch.load("experiments/eval_dump_model999.pt"); X = d["data"]; C = {c: i for i, c in enumerate(d["cols"])}; dt = d["step_dt"]
T, N, F = X.shape; g = lambda c: X[:, :, C[c]]
print("T,N,dt", T, N, dt)
q = lambda x: [round(v, 3) for v in torch.quantile(x.flatten().float(), torch.tensor([.05, .5, .95])).tolist()]
# 1) rest: early in episode, gear far from EE and on floor
rest = (g("ep_len") >= 2) & (g("ep_len") <= 6) & (g("dist") > 0.09) & (g("gz") < 0.215)
print("REST n", int(rest.sum()), "obj_v", q(g("obj_v")[rest]), "obj_w", q(g("obj_w")[rest]), "gz", q(g("gz")[rest]))
# 2) finite-difference relative position (gear in wrist frame) vs velocity-based vrel
rel = X[:, :, C["relx"]:C["relz"] + 1]
fd = torch.norm(rel[1:] - rel[:-1], dim=2) / dt
ok = (g("reset")[1:] == 0) & (g("ep_len")[1:] > 1)
base = (g("fj") > .3) & (g("fj") < .7) & (g("dist") < .07) & (g("gz") > .245)
b1 = base[1:] & base[:-1] & ok
print("BASE&LIFTED steps", int(b1.sum()), " fd_rel_speed", q(fd[b1]), " vrel", q(g("vrel")[1:][b1]), " obj_v", q(g("obj_v")[1:][b1]), " ee_v", q(g("ee_v")[1:][b1]))
print("  gz", q(g("gz")[base]), " relx/y/z", q(rel[..., 0][base]), q(rel[..., 1][base]), q(rel[..., 2][base]))
print("  innerL", q(g("innerL")[base]), "innerL_tgt", q(g("innerL_tgt")[base]), "innerR", q(g("innerR")[base]), "fj", q(g("fj")[base]))
free = (g("fj") > .3) & (g("fj") < .7) & (g("dist") > .15)
print("FREE  innerL", q(g("innerL")[free]), "innerR", q(g("innerR")[free]), "innerL_tgt", q(g("innerL_tgt")[free]))
# 3) one long base streak time series
import itertools
for n in range(N):
    s = base[:, n].int(); best = 0; run = 0
    for t in range(T):
        run = run + 1 if s[t] else 0
        if run >= 25: break
    if run >= 25:
        t0 = t - 24; print(f"env {n} streak from t={t0}")
        for tt in range(t0 - 3, t0 + 26, 2):
            r = X[tt, n]
            print(f" t{tt:4d} gz={r[C['gz']]:.3f} fj={r[C['fj']]:.3f} fvel={r[C['fvel']]:+.2f} dist={r[C['dist']]:.3f} rel=({r[C['relx']]:+.3f},{r[C['rely']]:+.3f},{r[C['relz']]:+.3f}) objv={r[C['obj_v']]:.2f} objw={r[C['obj_w']]:.1f} eev={r[C['ee_v']]:.2f} iL={r[C['innerL']]:+.3f} iR={r[C['innerR']]:+.3f}")
        break
