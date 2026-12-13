"""12-02 cuRobo hybrid (large) vs all-RL (model_8800 -> Reorient V3 -> model_5700), same seeds. Markdown on stdout.
Inputs: <D>/eval/{hybrid,rlonly}_s{seed}.pt (pipe_reorient --out) + *_hyb.pt (hybrid_pipe.py extras). D = argv[1]."""
import os, sys, numpy as np, torch
D = sys.argv[1]; SEEDS = (42, 7, 123); BINS = ((0, 15), (15, 30), (30, 60), (60, 181))
def load(tag):
    R = []
    for s in SEEDS:
        f = os.path.join(D, "eval", f"{tag}_s{s}.pt")
        if not os.path.exists(f): return None
        R.append((torch.load(f, weights_only=False), torch.load(f[:-3] + "_hyb.pt", weights_only=False)))
    return R
def shelf_contacts(d, x):  # per env: any shelf box within 3 mm (render-mesh monitor) in the middle segment / in the insertion
    m = d["mon"]; ev = m["events"]; names = m["box_names"]; N = len(d["seated"])
    seg, ins = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
    th, ts = d["t_hand"].long(), x["t_seg"].long()
    for row in ev.tolist():
        env, grp, box, t = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        if "shelf" not in names[box] or th[env] < 0 or t < th[env]: continue
        if ts[env] < 0 or t < ts[env]: seg[env] = True
        else: ins[env] = True
    return seg, ins
pc = lambda m: 100.0 * float(m.float().mean()) if m.numel() else float("nan")
q = lambda v, p: float(np.quantile(v.numpy(), p)) if v.numel() else float("nan")
H = {"hybrid": "cuRobo hybrid: model_8800 (to 5 cm lift) → cuRobo → model_5700", "rlonly": "all-RL: model_8800 → Reorient V3 → model_5700"}
rows = {}
for tag in ("hybrid", "rlonly"):
    R = load(tag)
    if R is None: print(f"{tag}: missing"); continue
    cat = lambda k: torch.cat([d[k] for d, _ in R]); catx = lambda k: torch.cat([x[k] for _, x in R])
    N = len(cat("seated")); seated = cat("seated").bool(); th = cat("t_hand"); Hd = th >= 0; ih = cat("hand")[:, 3]
    sc = [shelf_contacts(d, x) for d, x in R]; sseg = torch.cat([a for a, _ in sc]); sins = torch.cat([b for _, b in sc])
    tseat = catx("t_seat").float(); tseg = catx("t_seg").float(); jm, jr, jn = catx("jerk_max"), catx("jerk_rms"), catx("jerk_n")
    pf = {}; npl = 0
    for i, (d, x) in enumerate(R):
        npl += len(x["plan"])
        for k, v in x["plan_fail"].items(): pf[v] = pf.get(v, 0) + 1
    r = dict(n=N, per_seed=[round(100 * float(d["seated"].float().mean()), 1) for d, _ in R], seated=pc(seated), handed=pc(Hd), drop=pc(cat("term") == 2),
             bins=[(pc(seated[Hd & (ih >= lo) & (ih < hi)]), int((Hd & (ih >= lo) & (ih < hi)).sum())) for lo, hi in BINS],
             shelf_seg=pc(sseg[Hd]), shelf_ins=pc(sins[Hd]), t_hand=q(th[Hd].float() * 0.02, .5), seg_dur=q(((tseg - th.float()) * 0.02)[Hd & (tseg >= 0)], .5),
             t_seat50=q(tseat[seated & (tseat >= 0)] * 0.02, .5), t_seat90=q(tseat[seated & (tseat >= 0)] * 0.02, .9),
             jmax50=q(jm[jn > 0], .5), jmax90=q(jm[jn > 0], .9), jrms50=q(jr[jn > 0], .5), planned=npl, planfail=pf)
    if tag == "hybrid":
        B = cat("bridge"); bh = cat("bheld").bool(); done = ~torch.isnan(B[:, 0])
        reach = done & bh & (B[:, 2] < 10) & (B[:, 1] < 4) & ((B[:, 0] - 0.479).abs() < 0.01)
        r.update(path_done=pc(done[Hd]), reach=pc(reach[Hd]), held_end=pc(bh[Hd & done]), end_xy=q(B[done & bh, 1], .5), end_tilt=q(B[done & bh, 2], .9))
        ee = [v.get("ee_err_mm", 0.0) for _, x in R for v in x["plan"].values()]; r["ee_err_max"] = max(ee) if ee else float("nan")
        r["speed"] = R[0][1]["speed"]
    rows[tag] = r
if rows:
    T = [t for t in ("hybrid", "rlonly") if t in rows]
    print("| metric | " + " | ".join(H[t] for t in T) + " |"); print("|---|" + "---|" * len(T))
    line = lambda lab, f: print(f"| {lab} | " + " | ".join(f(rows[t]) for t in T) + " |")
    line("**seated (end to end), 3-seed mean**", lambda r: f"**{r['seated']:.1f} %** ({' / '.join(map(str, r['per_seed']))})")
    line("hand-off reached (lift 5 cm / near the axle)", lambda r: f"{r['handed']:.1f} %")
    for k, (lo, hi) in enumerate(BINS):
        line(f"seated by in-hand at the hand-off {lo}–{hi if hi < 181 else ''}°", lambda r, k=k: f"{r['bins'][k][0]:.1f} % (n {r['bins'][k][1]})")
    line("cuRobo plan failures (of planned)", lambda r: f"{sum(r['planfail'].values())} / {r['planned']} {r['planfail']}" if r["planned"] else "-")
    line("shelf within 3 mm: middle segment / insertion (% of handed off)", lambda r: f"{r['shelf_seg']:.1f} / {r['shelf_ins']:.1f}")
    line("drop termination", lambda r: f"{r['drop']:.1f} %")
    line("hand-off time p50", lambda r: f"{r['t_hand']:.2f} s")
    line("middle segment duration p50 (cuRobo path + settle / Reorient to switch)", lambda r: f"{r['seg_dur']:.2f} s")
    line("time to seated p50 / p90 (successes)", lambda r: f"{r['t_seat50']:.2f} / {r['t_seat90']:.2f} s")
    line("executed arm jerk in the middle segment: max p50 / p90, rms p50 (rad/s³)", lambda r: f"{r['jmax50']:.0f} / {r['jmax90']:.0f}, {r['jrms50']:.0f}")
    if "hybrid" in rows:
        h = rows["hybrid"]
        print(f"\nHybrid only: path speed ×{h['speed']}; at the path end (of handed off) path completed {h['path_done']:.1f} %, gear still held {h['held_end']:.1f} % (of completed), "
              f"REACHED (held, tilt < 10°, xy < 4 mm, z ± 1 cm) {h['reach']:.1f} %; held gears: xy p50 {h['end_xy']:.1f} mm, tilt p90 {h['end_tilt']:.1f}°; EE frame check (cuRobo FK vs sim) max {h['ee_err_max']:.2f} mm")
