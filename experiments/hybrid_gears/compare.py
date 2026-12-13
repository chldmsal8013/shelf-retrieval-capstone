"""12-03 end-to-end comparison table (hybrid vs all-RL, any gear). Markdown on stdout.
usage: python compare.py --title T --seeds 42 7 123 1001 2002 --row "label=path/prefix" [--row ...] [--json out.json]
Each row reads <prefix>_s<seed>.pt (pipe_reorient result) and, if present, <prefix>_s<seed>_hyb.pt (hybrid_pipe metrics: middle
segment jerk, first seated step, cuRobo plan results). A row with a missing seed file is reported as missing.
Metrics: seated (5-seed mean + per seed), hand-off reached, drop termination, seated per in-hand bin at the hand-off, middle-segment
(cuRobo path / Reorient) executed jerk max p50 / p90, time to seat p50 / p90 (s, from the episode start, seated envs), and for hybrid
rows: plan failure % of planned with reasons, path completed, REACHED and insertion success given REACHED."""
import argparse, collections, json, os, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--title", default=""); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 1001, 2002])
ap.add_argument("--row", action="append", default=[]); ap.add_argument("--json", default=None); a = ap.parse_args()
BINS = ((0, 15), (15, 30), (30, 60), (60, 181)); DT = 0.02
pc = lambda m: 100.0 * float(m.float().mean()) if m.numel() else float("nan")
qs = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
rows, labels = {}, []
for spec in a.row:
    lab, pre = spec.split("=", 1); labels.append(lab)
    R = []
    for s in a.seeds:
        f = f"{pre}_s{s}.pt"
        if not os.path.exists(f): R = None; break
        x = f"{pre}_s{s}_hyb.pt"; R.append((torch.load(f, weights_only=False), torch.load(x, weights_only=False) if os.path.exists(x) else None))
    if R is None: rows[lab] = None; continue
    cat = lambda k: torch.cat([d[k] for d, _ in R])
    se = cat("seated").bool(); H = cat("t_hand") >= 0; ih = cat("hand")[:, 3]
    r = dict(src=pre, per=[round(pc(d["seated"].bool()), 1) for d, _ in R], mean=pc(se), H=pc(H), drop=pc(cat("term") == 2), n=int(len(se)),
             bins=[(pc(se[H & (ih >= lo) & (ih < hi)]), int((H & (ih >= lo) & (ih < hi)).sum())) for lo, hi in BINS])
    if all(x is not None for _, x in R):
        jm = torch.cat([x["jerk_max"][x["jerk_n"] > 0] for _, x in R]).numpy(); ts = torch.cat([x["t_seat"][x["t_seat"] >= 0] for _, x in R]).float().numpy() * DT
        r.update(jerk=(qs(jm, 50), qs(jm, 90)), tseat=(qs(ts, 50), qs(ts, 90)))
        if R[0][1].get("mode") == "hybrid":
            reasons = collections.Counter(); nb = collections.Counter(); fb = collections.Counter(); npl = 0
            for d, x in R:
                ihs = d["hand"][:, 3]
                for i, p in x["plan"].items():
                    npl += 1; v = float(ihs[i]); b = next((k for k, (lo, hi) in enumerate(BINS) if lo <= v < hi), 0); nb[b] += 1
                    if not p["ok"]: reasons[p["reason"]] += 1; fb[b] += 1
            B_ = cat("bridge"); bh = cat("bheld").bool(); done = ~torch.isnan(B_[:, 0])
            reach = done & bh & (B_[:, 2] < 10) & (B_[:, 1] < 4) & ((B_[:, 0] - 0.479).abs() < 0.01)
            r.update(npl=npl, nfail=sum(reasons.values()), reasons=dict(reasons.most_common()), fail_bins=[(fb[k], nb[k]) for k in range(4)],
                     done=pc(done[H]), reach=pc(reach[H]), ins_reach=pc(se[reach]))
    rows[lab] = r
L = [l for l in labels if rows[l] is not None]
print(f"### {a.title}\n\n256 envs × seeds {' / '.join(map(str, a.seeds))}" + "".join(f"; **{l}: missing**" for l in labels if rows[l] is None) + "\n")
print("| metric | " + " | ".join(L) + " |"); print("|---|" + "---|" * len(L))
P = lambda lab, f: print(f"| {lab} | " + " | ".join(f(rows[l]) for l in L) + " |")
P(f"**seated, {len(a.seeds)}-seed mean** (per seed)", lambda r: f"**{r['mean']:.1f} %** ({' / '.join(map(str, r['per']))})")
P("hand-off reached", lambda r: f"{r['H']:.1f} %")
for k, (lo, hi) in enumerate(BINS):
    P(f"seated, in-hand {lo}–{hi if hi < 181 else ''}° at the hand-off", lambda r, k=k: f"{r['bins'][k][0]:.1f} % (n {r['bins'][k][1]})")
P("drop termination", lambda r: f"{r['drop']:.1f} %")
P("middle segment jerk max p50 / p90 (rad/s³)", lambda r: f"{r['jerk'][0]:.0f} / {r['jerk'][1]:.0f}" if "jerk" in r else "–")
P("time to seat p50 / p90 (s, from the episode start)", lambda r: f"{r['tseat'][0]:.2f} / {r['tseat'][1]:.2f}" if "tseat" in r else "–")
P("cuRobo plan failures (% of planned)", lambda r: f"{100 * r['nfail'] / max(r['npl'], 1):.1f} % ({r['nfail']} / {r['npl']})" if "npl" in r else "–")
for k, (lo, hi) in enumerate(BINS):
    P(f"plan failures, in-hand {lo}–{hi if hi < 181 else ''}°", lambda r, k=k: f"{100 * r['fail_bins'][k][0] / max(r['fail_bins'][k][1], 1):.1f} % ({r['fail_bins'][k][0]} / {r['fail_bins'][k][1]})" if "npl" in r else "–")
P("cuRobo path completed (of handed off)", lambda r: f"{r['done']:.1f} %" if "done" in r else "–")
P("REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off)", lambda r: f"{r['reach']:.1f} %" if "reach" in r else "–")
P("insertion success from REACHED", lambda r: f"{r['ins_reach']:.1f} %" if "ins_reach" in r else "–")
for l in L:
    r = rows[l]
    if "reasons" in r and r["nfail"]:
        print(f"\n**{l}** plan failures by reason: " + ", ".join(f"{k} {v} ({100 * v / r['nfail']:.0f} % of failures, {100 * v / r['npl']:.1f} % of planned)" for k, v in r["reasons"].items()))
print("\nSources: " + "; ".join(f"{l} = `{rows[l]['src']}_s*.pt`" for l in L))
if a.json: json.dump({l: rows[l] for l in labels}, open(a.json, "w"), indent=1)
