"""Report for stage G (user item ①, 12-03): auto-release sweep, large all-RL and hybrid. Writes experiments/<today>_release_sweep.md.
Per method x condition, % of all episodes (5 seeds x 256):
  seated; drop = drop termination (any time); drop before release = drop termination with no release;
  released; seated given released; released, not seated, split by the gear at the episode end: tilted (tilt >= 10 deg: stuck tilted
  on the axle or flipped) / not tilted (bounced off, lying beside the axle or still above it).
10 deg / 0.326 = the existing results (hybrid_ft/e2e/rlonly, hybrid_v2/e2e/v1f)."""
import os, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); O = "experiments/day_1206/G"; SEEDS = (42, 7, 123, 1001, 2002)
BASE = {"all-RL": "experiments/hybrid_ft/e2e/rlonly", "hybrid": "experiments/hybrid_v2/e2e/v1f"}
SUB = {"all-RL": "allrl", "hybrid": "hyb"}
CONDS = [(10, "0.326"), (15, "0.326"), (20, "0.326"), (10, "0.318"), (15, "0.318"), (20, "0.318")]
pc = lambda m, n: 100.0 * float(m.sum()) / max(n, 1)
def load(pre):
    fs = [f"{pre}_s{s}.pt" for s in SEEDS]
    if not all(os.path.exists(f) for f in fs): return None, sum(os.path.exists(f) for f in fs)
    return [torch.load(f, weights_only=False) for f in fs], 5
def metrics(R):
    cat = lambda k: torch.cat([d[k] for d in R]); se = cat("seated").bool(); n = len(se)
    rel = cat("t_rel") >= 0; drop = cat("term") == 2; et = cat("end")[:, 2]
    rns = rel & ~se
    return dict(per=[round(100 * float(d["seated"].float().mean()), 1) for d in R], seated=pc(se, n), drop=pc(drop, n), drop_pre=pc(drop & ~rel, n),
                rel=pc(rel, n), rel_seat=pc(rel & se, int(rel.sum())), rns=pc(rns, n), rns_tilt=pc(rns & (et >= 10), n), rns_flat=pc(rns & (et < 10), n),
                norel=pc(~rel & ~drop & ~se, n))
L = [f"# Auto-release condition sweep, large ({datetime.date.today().isoformat()})", "",
     "User item ① (12-03), evaluation only. The auto release fires on the first step (after the grace steps) with the gear within 4 mm "
     "of the axle, root z in [lower bound, 0.340] and tilt < limit. Swept: tilt limit 10 / 15 / 20 deg x lower bound 0.326 (as before) / "
     "0.318 (gear bottom 18 mm onto the axle; the fingertips reach the plate at root ~0.318). Everything else unchanged. Large all-RL "
     "(carry model_8800 → Reorient V3 → insertion model_5700) and large hybrid (cuRobo planner v2 + V2_V1FIRST=1, insertion model_9200), "
     "256 envs × seeds 42 / 7 / 123 / 1001 / 2002. Runs: `experiments/day_1206/stage_G.sh` (wrapper `relsweep_pipe.py`, options "
     "REL_TILT / REL_ZMIN; defaults reproduce the old rule). 10° / 0.326 rows = the existing 12-03 results.", "",
     "All values are % of episodes, except *seated given released* (% of released).", "",
     "| method | tilt limit | z lower bound | **seated, 5-seed** | Δ vs 10° / 0.326 | per seed | drop (any) | drop before release | released | seated given released | released, not seated: tilted ≥ 10° | released, not seated: not tilted (bounced / beside) | never released, no drop |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
chk = []
for m in ("all-RL", "hybrid"):
    b = None
    for t, z in CONDS:
        pre = BASE[m] if (t, z) == (10, "0.326") else f"{O}/{SUB[m]}/t{t}_z{z}"
        R, k = load(pre)
        if R is None: L.append(f"| {m} | {t}° | {z} | not run ({k} / 5 seeds) | | | | | | | | | |"); continue
        r = metrics(R); b = r if (t, z) == (10, "0.326") else b
        d = f"{r['seated'] - b['seated']:+.1f}" if b is not None and (t, z) != (10, "0.326") else "–"
        L.append(f"| {m} | {t}° | {z} | **{r['seated']:.1f} %** | {d} | {' / '.join(map(str, r['per']))} | {r['drop']:.1f} | {r['drop_pre']:.1f} | "
                 f"{r['rel']:.1f} | {r['rel_seat']:.1f} | {r['rns_tilt']:.1f} | {r['rns_flat']:.1f} | {r['norel']:.1f} |")
    f = f"{O}/{SUB[m]}/t10_z0.326_s42.pt"
    if os.path.exists(f):
        chk.append(f"{m} seed 42: {100 * float(torch.load(f, weights_only=False)['seated'].float().mean()):.1f} % through the wrapper vs "
                   f"{100 * float(torch.load(BASE[m] + '_s42.pt', weights_only=False)['seated'].float().mean()):.1f} % existing")
L += ["", "Check that the wrapper with the defaults reproduces the old rule (10° / 0.326, seed 42, rerun): " + ("; ".join(chk) if chk else "not run") + ".", "",
      "Seated is counted at any step (xy < 2 mm, root z < 0.310). The hybrid's cuRobo plan failures end the env and count in the last column."]
out = f"experiments/{datetime.date.today().isoformat()}_release_sweep.md"
open(out, "w").write("\n".join(L) + "\n"); print("G report ->", out)
