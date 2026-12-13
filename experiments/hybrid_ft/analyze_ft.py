"""12-02 hybrid insertion fine-tune: 5-seed end-to-end table (fine-tuned insertion vs model_5700 in the hybrid vs all-RL) and the
cuRobo plan-failure breakdown. Inputs: hybrid_ft/e2e/{ft<k>,base,rlonly}_s<seed>.pt (+ _hyb.pt), best.txt. Markdown on stdout."""
import os, collections, numpy as np, torch
D = os.path.dirname(os.path.abspath(__file__)); E = os.path.join(D, "e2e"); SEEDS = (42, 7, 123, 1001, 2002)
BINS = ((0, 15), (15, 30), (30, 60), (60, 181))
K = open(os.path.join(D, "best.txt")).read().strip()
TAGS = {f"ft{K}": f"hybrid, fine-tuned insertion (model_{K})", "base": "hybrid, model_5700", "rlonly": "all-RL (model_8800 → V3 → model_5700)"}
pc = lambda m: 100.0 * float(m.float().mean()) if m.numel() else float("nan")
def load(t):
    R = []
    for s in SEEDS:
        f = os.path.join(E, f"{t}_s{s}.pt")
        if not os.path.exists(f): return None
        x = os.path.join(E, f"{t}_s{s}_hyb.pt")
        R.append((torch.load(f, weights_only=False), torch.load(x, weights_only=False) if os.path.exists(x) else None))
    return R
rows = {}
for t in TAGS:
    R = load(t)
    if R is None: print(f"{t}: missing"); continue
    cat = lambda k: torch.cat([d[k] for d, _ in R])
    se = cat("seated").bool(); H = cat("t_hand") >= 0; ih = cat("hand")[:, 3]
    r = dict(per=[round(pc(d["seated"].bool()), 1) for d, _ in R], mean=pc(se), H=pc(H), drop=pc(cat("term") == 2),
             bins=[(pc(se[H & (ih >= lo) & (ih < hi)]), int((H & (ih >= lo) & (ih < hi)).sum())) for lo, hi in BINS])
    if t != "rlonly":
        B = cat("bridge"); bh = cat("bheld").bool(); done = ~torch.isnan(B[:, 0])
        reach = done & bh & (B[:, 2] < 10) & (B[:, 1] < 4) & ((B[:, 0] - 0.479).abs() < 0.01)
        r.update(done=pc(done[H]), reach=pc(reach[H]), ins_given_reach=pc(se[reach]), ins_given_done_held=pc(se[done & bh]))
    rows[t] = r
T = list(rows)
print("### End to end, 256 envs × seeds 42 / 7 / 123 / 1001 / 2002\n")
print("| metric | " + " | ".join(TAGS[t] for t in T) + " |"); print("|---|" + "---|" * len(T))
L = lambda lab, f: print(f"| {lab} | " + " | ".join(f(rows[t]) for t in T) + " |")
L("**seated, 5-seed mean**", lambda r: f"**{r['mean']:.1f} %** ({' / '.join(map(str, r['per']))})")
L("hand-off reached", lambda r: f"{r['H']:.1f} %")
for k, (lo, hi) in enumerate(BINS):
    L(f"seated, in-hand {lo}–{hi if hi < 181 else ''}°", lambda r, k=k: f"{r['bins'][k][0]:.1f} % (n {r['bins'][k][1]})")
L("cuRobo path completed (of handed off)", lambda r: f"{r['done']:.1f} %" if "done" in r else "–")
L("REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off)", lambda r: f"{r['reach']:.1f} %" if "reach" in r else "–")
L("**insertion success from REACHED states**", lambda r: f"**{r['ins_given_reach']:.1f} %**" if "reach" in r else "–")
L("insertion success from any held path end", lambda r: f"{r['ins_given_done_held']:.1f} %" if "reach" in r else "–")
L("drop termination", lambda r: f"{r['drop']:.1f} %")

# plan failures (model_5700 hybrid runs; the carry and planning before the insertion do not depend on the insertion policy)
R = load("base")
if R:
    reasons = collections.Counter(); byb = collections.defaultdict(collections.Counter); nb = collections.Counter(); gc = collections.Counter()
    esc_ok, esc_fail, clr_fail = [], [], []
    for d, x in R:
        ih = d["hand"][:, 3]
        for i, p in x["plan"].items():
            b = next(k for k, (lo, hi) in enumerate(BINS) if lo <= float(ih[i]) < hi) if not np.isnan(float(ih[i])) else 0
            nb[b] += 1
            if p["ok"]:
                esc_ok.append(p.get("escape_mm", 0.0)); continue
            reasons[p["reason"]] += 1; byb[b][p["reason"]] += 1
            if p["reason"] == "goal collision": gc[p.get("goal_coll", "?")] += 1
            if p["reason"].startswith("path"): esc_fail.append(p.get("escape_mm", 0.0)); clr_fail.append(p.get("start_clear_mm", 0.0))
    n = sum(nb.values()); nf = sum(reasons.values())
    print(f"\n### cuRobo plan failures, 5 seeds: {nf} of {n} planned ({100 * nf / n:.1f} %)\n")
    print("| reason | count | % of failures | % of planned |"); print("|---|---|---|---|")
    for k, v in reasons.most_common(): print(f"| {k} | {v} | {100 * v / nf:.1f} | {100 * v / n:.1f} |")
    print("\n| in-hand at the hand-off | planned | failed % | by reason |"); print("|---|---|---|---|")
    for b, (lo, hi) in enumerate(BINS):
        f = sum(byb[b].values()); print(f"| {lo}–{hi if hi < 181 else ''}° | {nb[b]} | {100 * f / max(nb[b], 1):.1f} | {dict(byb[b])} |")
    print(f"\nGoal collision (closest object at the scene-free IK solution): {dict(gc)}")
    q = lambda v: np.round(np.percentile(v, [10, 50, 90]), 1).tolist() if len(v) else "-"
    print(f"Path failures: escape distance p10/50/90 {q(esc_fail)} mm (successes {q(esc_ok)} mm); start clearance {q(clr_fail)} mm")
