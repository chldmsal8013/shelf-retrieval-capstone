"""12-01 step 2: per-stage outcome of the transfer runs (runs/{medium,small}_s{seed}.pt) next to the large reference
(reorient/v3/e2e/v3sw_s{seed}.pt, same chain with the large carry model_8800). Seeds 42 / 7 / 123 pooled, % of all envs.
Stages (pipe_reorient.py --out tensors):
  lifted        lift_ever
  handed off    t_hand >= 0 (gear held within 3 cm of the axle)
  lost in carry gear lost (t_loss >= 0) in the carry phase (loss_phase 0)
  switched      reorient -> insertion switch happened (t_ro >= 0)
  lost in reorient / in insertion   gear lost after the hand-off, before / after the switch
  upright @switch   tilt <= 12 deg at the switch (V3 tilt limit)
  near @switch  xy <= 20 mm at the switch (V3 xy limit); in V3 range = the env's V3-range success (ro_succ)
  released      the auto release fired (t_rel >= 0)
  seated        xy < 2 mm, z < 0.31, tilt < 10 at any step
  drop          object_dropping termination (term 2), any phase"""
import os, torch
R = os.path.dirname(os.path.abspath(__file__))
RUNS = {"large (ref, model_8800)": [os.path.join(R, "../reorient/v3/e2e/v3sw_s%d.pt" % s) for s in (42, 7, 123)],
        "medium (CarryFix model_4600)": [os.path.join(R, "runs/medium_s%d.pt" % s) for s in (42, 7, 123)],
        "small (CarryFix-Small model_6500)": [os.path.join(R, "runs/small_s%d.pt" % s) for s in (42, 7, 123)]}
pc = lambda m, n: f"{100.0 * float(m.sum()) / n:.1f}"
rows, per_seed = [], {}
for name, files in RUNS.items():
    D = [torch.load(f, weights_only=False) for f in files if os.path.exists(f)]
    if not D: rows.append((name, None)); continue
    per_seed[name] = [round(100.0 * float(d["seated"].float().mean()), 1) for d in D]
    cat = lambda k: torch.cat([d[k] for d in D])
    n = len(cat("seated")); H = cat("t_hand") >= 0; sw = cat("t_ro") >= 0; st = cat("ro_state"); tl = cat("t_loss"); lp = cat("loss_phase"); tr = cat("t_ro")
    lost_carry = (tl >= 0) & (lp == 0); lost_after = (tl >= 0) & (lp == 1)
    lost_ro = lost_after & (~sw | (tl < tr)); lost_ins = lost_after & sw & (tl >= tr)
    up = sw & (st[:, 2] <= 12); near = sw & (st[:, 1] <= 20)
    ih = cat("hand")[:, 3]
    bins = " / ".join(f"{pc(cat('seated') & H & (ih >= lo) & (ih < hi), max(1, int((H & (ih >= lo) & (ih < hi)).sum())))}"
                      for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 181)))
    rows.append((name, dict(n=n, lifted=pc(cat("lift_ever"), n), lost_carry=pc(lost_carry, n), handed=pc(H, n), switched=pc(sw, n), lost_ro=pc(lost_ro, n),
                            up=pc(up, n), near=pc(near, n), upnear=pc(up & near, n), inrange=pc(cat("ro_succ"), n), released=pc(cat("t_rel") >= 0, n),
                            lost_ins=pc(lost_ins, n), seated=pc(cat("seated"), n), drop=pc(cat("term") == 2, n), bins=bins,
                            sw_xy=[round(v, 1) for v in st[sw, 1].quantile(torch.tensor([.1, .5, .9])).tolist()] if sw.any() else "-",
                            sw_z=[round(v, 3) for v in st[sw, 0].quantile(torch.tensor([.1, .5, .9])).tolist()] if sw.any() else "-",
                            sw_tilt=[round(v, 1) for v in st[sw, 2].quantile(torch.tensor([.1, .5, .9])).tolist()] if sw.any() else "-")))
cols = [("lifted", "lifted"), ("lost_carry", "lost in carry"), ("handed", "handed off"), ("lost_ro", "lost in reorient"), ("switched", "switched to insertion"),
        ("up", "upright @switch (tilt ≤ 12°)"), ("near", "near axle @switch (xy ≤ 20 mm)"), ("upnear", "upright and near"), ("inrange", "in V3 range"),
        ("released", "released"), ("lost_ins", "lost in insertion"), ("seated", "**seated (end to end)**"), ("drop", "drop termination (any phase)")]
names = [r[0] for r in rows]
print("| stage (% of all envs, seeds 42/7/123 pooled) | " + " | ".join(names) + " |")
print("|---|" + "---|" * len(names))
for k, lab in cols:
    print(f"| {lab} | " + " | ".join((r[1][k] if r[1] else "missing") for r in rows) + " |")
print("| seated per seed (42 / 7 / 123) | " + " | ".join(" / ".join(map(str, per_seed.get(nm, []))) or "-" for nm in names) + " |")
print("| seated / handed off by in-hand 0–15 / 15–30 / 30–60 / 60+ | " + " | ".join((r[1]["bins"] if r[1] else "-") for r in rows) + " |")
for k, lab in (("sw_z", "gear z at switch p10/50/90"), ("sw_xy", "xy mm at switch p10/50/90"), ("sw_tilt", "tilt at switch p10/50/90")):
    print(f"| {lab} | " + " | ".join((str(r[1][k]) if r[1] else "-") for r in rows) + " |")
