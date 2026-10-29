import torch
d = torch.load("experiments/eval_dump_model999.pt"); X = d["data"]; C = {c: i for i, c in enumerate(d["cols"])}; dt = d["step_dt"]
T, N, _ = X.shape
def runs(m):
    out = torch.zeros(len(m), dtype=torch.long); run = 0
    for i, v in enumerate(m.tolist()):
        run = run + 1 if v else 0; out[i] = run
    # length of the run each step belongs to
    L = torch.zeros_like(out); i = len(m) - 1
    while i >= 0:
        if out[i] > 0:
            k = int(out[i]); L[i - k + 1:i + 1] = k; i -= k
        else: i -= 1
    return L
knock, hold = [], []
for n in range(N):
    rs = (X[:, n, C["reset"]] > 0).nonzero().flatten().tolist()
    for a, b in zip([0] + rs, rs):
        E = X[a + (1 if a in rs else 0):b, n]
        if len(E) < 5: continue
        g = lambda c: E[:, C[c]]
        lifted = g("gz") > .245
        base = lifted & (g("fj") > .3) & (g("fj") < .7) & (g("dist") < .07)
        lr = runs(lifted); hr = runs(lifted & (g("dist") < .10) & (g("fj") > .3) & (g("fj") < .7))
        vz = torch.zeros(len(E)); vz[1:] = (g("gz")[1:] - g("gz")[:-1]) / dt
        F = torch.stack([g("dist"), g("relx"), g("rely"), g("relz"), g("vrel"), g("wrel"), g("obj_v"), g("obj_w"), vz.abs(), g("fvel").abs(), g("fj")], 1)
        if base.any() and lr.max() < 10:          # knock episode: base fires but gear airborne < 10 steps
            knock.append(F[base])
        hold.append(F[base & (hr >= 30)])         # steps inside a long, real hold
K, H = torch.cat(knock), torch.cat(hold)
names = ["dist", "relx", "rely", "relz", "vrel", "wrel", "obj_v", "obj_w", "|gz_rate|", "|fvel|", "fj"]
print(f"knock-step n={len(K)}  hold-step n={len(H)}")
def auc(a, b):  # P(a > b)
    a = a[:, None]; b = b[None, :]; return float(((a > b).float() + 0.5 * (a == b).float()).mean())
q = lambda x: "/".join(f"{v:.3f}" for v in torch.quantile(x, torch.tensor([.05, .5, .95])).tolist())
print(f"{'feature':10s} {'knock p5/50/95':>24s} {'hold p5/50/95':>24s}  AUC(knock>hold)")
for i, nm in enumerate(names):
    print(f"{nm:10s} {q(K[:, i]):>24s} {q(H[:, i]):>24s}  {auc(K[:, i], H[:, i]):.2f}")
