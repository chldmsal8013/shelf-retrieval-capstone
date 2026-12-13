"""12-02 large neighbour fine-tune: stage 1 (large carry) of the sequential task in layout C, fine-tuned checkpoint vs model_8800,
seeds 42 / 7 / 123 x 64 envs (multi_carry.py, the same start poses per seed). Markdown on stdout."""
import os, torch
D = os.path.dirname(os.path.abspath(__file__)); E = os.path.join(D, "eval"); K = open(os.path.join(D, "best.txt")).read().strip()
SEEDS = (42, 7, 123)
pc = lambda m: f"{100.0 * float(m.float().mean()):.1f}"
def tilt(q): return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
def load(p): return [torch.load(os.path.join(E, f"{p}_s{s}.pt"), weights_only=False) for s in SEEDS if os.path.exists(os.path.join(E, f"{p}_s{s}.pt"))]
cat = lambda L, f: torch.cat([f(d) for d in L])
print(f"### Layout C, stage 1 (large carry), {len(SEEDS)} seeds × 64 envs\n")
print("| metric | model_8800 | fine-tuned model_" + K + " |"); print("|---|---|---|")
res = {}
for tag in ("8800", "ft" + K):
    ch, so = load("chain_" + tag), load("solo_" + tag)
    r = {"n": sum(len(d["handed"]) for d in ch), "solo_h": pc(cat(so, lambda d: d["handed"])) if so else "-", "solo_l": pc(cat(so, lambda d: d["lifted"])) if so else "-",
         "ch_h": pc(cat(ch, lambda d: d["handed"])), "ch_l": pc(cat(ch, lambda d: d["lifted"])), "drop": pc(cat(ch, lambda d: d["term"] == 2))}
    clean = cat(ch, lambda d: d["handed"]).bool()
    for o in ("medium", "small"):
        s0, s1 = cat(ch, lambda d: d["start_oth"][o]), cat(ch, lambda d: d["end_oth"][o])
        dsp = (s1[:, :2] - s0[:, :2]).norm(dim=1) * 1e3; tp = (tilt(s1[:, 3:]) > 30) & (tilt(s0[:, 3:]) <= 30)
        r[o] = (pc(dsp > 5), pc(dsp > 20), pc(tp), pc(s1[:, 2] < 0.18), f"{float(dsp.median()):.0f} / {float(dsp.quantile(0.9)):.0f}")
        clean &= (dsp < 20) & ~tp
    r["clean"] = pc(clean); res[tag] = r
A, B = res["8800"], res["ft" + K]
rows = [("large handed off, solo (nothing else on the floor)", "solo_h"), ("large lifted, solo", "solo_l"),
        ("**large handed off, with medium + small on the floor**", "ch_h"), ("large lifted, with neighbours", "ch_l"), ("large drop termination, with neighbours", "drop"),
        ("**clean hand-off: handed off, both neighbours moved < 20 mm and not tipped**", "clean")]
for lab, k in rows: print(f"| {lab} | {A[k]} % | {B[k]} % |")
for o in ("medium", "small"):
    for i, lab in enumerate(("moved > 5 mm", "moved > 20 mm", "tipped (tilt > 30°)", "off the floor")):
        print(f"| {o}: {lab} | {A[o][i]} % | {B[o][i]} % |")
    print(f"| {o}: displacement p50 / p90 mm | {A[o][4]} | {B[o][4]} |")
print(f"\nn = {A['n']} envs per cell (chain); seeds {SEEDS}; start poses identical between the two checkpoints (multi_carry jitter seeded per seed).")
