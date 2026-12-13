"""12-02 sequential-task readiness: tables for steps 1-3 (markdown on stdout). Runs: runs/ (multi_carry.py), seated/ (seq_insert.py)."""
import glob, math, os, sys, torch
R = os.path.dirname(os.path.abspath(__file__)); sys.argv = sys.argv[:1]
RAD = {"large": 0.031, "medium": 0.0245, "small": 0.0109}
LAY = {"A": {"large": (0.75, -0.095), "medium": (0.75, 0.010), "small": (0.75, 0.095)},
       "B": {"large": (0.75, 0.095), "medium": (0.75, -0.010), "small": (0.75, -0.095)},
       "C": {"large": (0.725, -0.080), "medium": (0.775, 0.005), "small": (0.725, 0.090)}}
WIN = dict(x=(0.72, 0.78), y=(-0.10, 0.10)); JIT = 0.005
G3 = ["large", "medium", "small"]
pc = lambda m: f"{100.0 * float(m.float().mean()):.1f}" if m.numel() else "-"
def tilt(q): return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def in_win(p, tol=0.0):  # centre inside the carry training window (+ tol) and lying flat
    return (p[:, 0] >= WIN["x"][0] - tol) & (p[:, 0] <= WIN["x"][1] + tol) & (p[:, 1] >= WIN["y"][0] - tol) & (p[:, 1] <= WIN["y"][1] + tol) & (tilt(p[:, 3:]) < 15) & (p[:, 2] > 0.18)

print("## Step 1: layouts (gear centres, m; shelf-1 floor x 0.55-0.95 (back wall inner face), side walls inner face y +-0.405)\n")
print("| layout | large | medium | small | edge gap L-M / M-S / L-S mm | min clearance side wall / back wall / floor front edge mm | centres in carry training window (x 0.72-0.78, y +-0.10) with +-5 mm jitter |")
print("|---|---|---|---|---|---|---|")
for L, P in LAY.items():
    gap = lambda a, b: (math.dist(P[a], P[b]) - RAD[a] - RAD[b]) * 1e3
    side, back, front = (min(f(g) - RAD[g] for g in G3) * 1e3 for f in (lambda g: 0.405 - abs(P[g][1]), lambda g: 0.95 - P[g][0], lambda g: P[g][0] - 0.55))
    ok = all(WIN["x"][0] <= P[g][0] - JIT and P[g][0] + JIT <= WIN["x"][1] and WIN["y"][0] <= P[g][1] - JIT and P[g][1] + JIT <= WIN["y"][1] for g in G3)
    print(f"| {L} | {P['large']} | {P['medium']} | {P['small']} | {gap('large', 'medium'):.0f} / {gap('medium', 'small'):.0f} / {gap('large', 'small'):.0f} | {side:.0f} / {back:.0f} / {front:.0f} | {'yes' if ok else 'NO'} |")

def load(pat):
    D = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(R, "runs", pat)))]
    return D
def cat(D, f): return torch.cat([f(d) for d in D]) if D else torch.zeros(0)

print("\n## Step 2: carry on the shared floor (CarryFix policies, 64 envs x seeds 42 / 7 pooled = 128 per cell)\n")
print("Chain = large (medium + small on the floor) -> medium (small on the floor; medium / small start where the large stage left them) -> small. "
      "Solo = the same gear and start pose with nothing else on the floor. Hand-off = held (env grasp mask) within 3 cm xy of the axle.\n")
print("| layout | gear | lifted solo / chain % | handed off solo / chain % | Δ hand-off (points) | start in training window and flat (chain) % |")
print("|---|---|---|---|---|---|")
SEQ = {}
for L in LAY:
    for g in G3:
        so = load(f"solo_{L}_s*_{g[0]}.pt"); ch = load(f"chain_{L}_s*_{g[0].upper()}.pt")
        if not so or not ch: print(f"| {L} | {g} | missing | | | |"); continue
        hs, hc = cat(so, lambda d: d["handed"]), cat(ch, lambda d: d["handed"])
        SEQ.setdefault(L, {})[g] = hc; SEQ[L].setdefault("solo", {})[g] = float(hs.float().mean())
        st = cat(ch, lambda d: d["start_obj"])
        print(f"| {L} | {g} | {pc(cat(so, lambda d: d['lifted']))} / {pc(cat(ch, lambda d: d['lifted']))} | {pc(hs)} / {pc(hc)} | "
              f"{100 * (float(hc.float().mean()) - float(hs.float().mean())):+.1f} | {pc(in_win(st))} |")

print("\n### Other gears during each stage (chain runs; displacement = start -> end of that stage)\n")
print("| layout | stage (gear carried) | other gear | moved > 5 mm % | moved > 20 mm % | tipped (tilt > 30°) % | off the floor % | disp p50 / p90 mm | still in window and flat after the stage % |")
print("|---|---|---|---|---|---|---|---|---|")
for L in LAY:
    for stg, oth in (("L", ["medium", "small"]), ("M", ["small"])):
        ch = load(f"chain_{L}_s*_{stg}.pt")
        if not ch: continue
        for o in oth:
            s0, s1 = cat(ch, lambda d: d["start_oth"][o]), cat(ch, lambda d: d["end_oth"][o])
            dsp = (s1[:, :2] - s0[:, :2]).norm(dim=1) * 1e3; tl0, tl1 = tilt(s0[:, 3:]), tilt(s1[:, 3:])
            print(f"| {L} | {dict(L='large', M='medium')[stg]} | {o} | {pc(dsp > 5)} | {pc(dsp > 20)} | {pc((tl1 > 30) & (tl0 <= 30))} | {pc((s1[:, 2] < 0.18) & (s0[:, 2] >= 0.18))} | "
                  f"{float(dsp.median()):.0f} / {float(dsp.quantile(0.9)):.0f} | {pc(in_win(s1))} |")

print("\n### Whole carry sequence (same env through the three stages)\n")
print("| layout | all three handed off (chain) % | product of solo hand-off rates % | product of chain per-stage rates % |")
print("|---|---|---|---|")
for L, v in SEQ.items():
    if all(g in v for g in G3):
        allh = v["large"] & v["medium"] & v["small"]
        ps = math.prod(v["solo"][g] for g in G3) * 100; pch = math.prod(float(v[g].float().mean()) for g in G3) * 100
        print(f"| {L} | {pc(allh)} | {ps:.1f} | {pch:.1f} |")

print("\n## Step 3: all-RL chain on the 3-axle base with gears already seated (256 envs x seeds 42 / 7 / 123)\n")
MOD = {}
if os.path.exists(os.path.join(R, "seated/models.txt")):
    for ln in open(os.path.join(R, "seated/models.txt")):
        g, ro, ins, base = ln.split(); MOD[g] = (ro, ins, base)
print("| gear (seated already) | models | seated solo base % (per seed) | seated with gears on the base % (per seed) | Δ (points) | handed off solo / with % | switched upright (tilt ≤ 12) solo / with % | drop solo / with % |")
print("|---|---|---|---|---|---|---|---|")
for g, se in (("medium", "large"), ("small", "large+medium")):
    W = [os.path.join(R, f"seated/{g}_with_{se}_s{s}.pt") for s in (42, 7, 123)]
    if g not in MOD or not all(os.path.exists(f) for f in W): print(f"| {g} ({se}) | missing | | | | | | |"); continue
    ro, ins, base = MOD[g]; B = [base + f"_s{s}.pt" for s in (42, 7, 123)]
    if not all(os.path.exists(f) for f in B): print(f"| {g} ({se}) | baseline missing ({base}) | | | | | | |"); continue
    w, b = [torch.load(f, weights_only=False) for f in W], [torch.load(f, weights_only=False) for f in B]
    ps = lambda D: [round(100 * float(d["seated"].float().mean()), 1) for d in D]
    sw_up = lambda D: torch.cat([(d["t_ro"] >= 0) & (d["ro_state"][:, 2] <= 12) for d in D])
    c = lambda D, k: torch.cat([d[k] for d in D])
    mb, mw = sum(ps(b)) / 3, sum(ps(w)) / 3
    print(f"| {g} ({se}) | {os.path.basename(os.path.dirname(ro))}/{os.path.basename(ro)}, {os.path.basename(os.path.dirname(ins))}/{os.path.basename(ins)} | {mb:.1f} ({' / '.join(map(str, ps(b)))}) | "
          f"{mw:.1f} ({' / '.join(map(str, ps(w)))}) | {mw - mb:+.1f} | {pc(c(b, 't_hand') >= 0)} / {pc(c(w, 't_hand') >= 0)} | {pc(sw_up(b))} / {pc(sw_up(w))} | {pc(c(b, 'term') == 2)} / {pc(c(w, 'term') == 2)} |")
    SD = [torch.load(f[:-3] + "_seated.pt", weights_only=False) for f in W]
    for nm in SD[0]["seated"]:
        xy = torch.cat([d[nm]["xy"] for d in SD]) * 1e3; rise = torch.cat([d[nm]["rise"] for d in SD]) * 1e3; tl = torch.cat([d[nm]["tilt"] for d in SD])
        print(f"|  ↳ seated {nm} disturbed | | max xy off axle p50/p90 {float(xy.median()):.1f}/{float(xy.quantile(.9)):.1f} mm | lifted > 10 mm {pc(rise > 10)} % | tilted > 10° {pc(tl > 10)} % | | | |")
