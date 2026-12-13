"""12-07 queue stage report (stage_tc.sh): experiments/2026-12-07_<tag>.md. usage: python report_tc.py <tag> <gear> <hybrid|rlonly>"""
import os, sys, glob, re, json, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); tag, g, M = sys.argv[1:4]; Q = "experiments/day_1207"; O = f"{Q}/{tag}"
S5, S3, SC = (42, 7, 123, 1001, 2002), (42, 7, 123), (1001, 2002)
rd = lambda f: open(f).read().strip() if os.path.exists(f) else ""
def sv(pre, s):
    f = f"{pre}_s{s}.pt"; return 100 * float(torch.load(f, weights_only=False)["seated"].float().mean()) if os.path.exists(f) else None
def mean(pre, seeds):
    v = [sv(pre, s) for s in seeds]; return None if any(x is None for x in v) else sum(v) / len(v)
f1 = lambda v: "–" if v is None else f"{v:.1f} %"
st = rd(f"{O}/start.txt").split(); _, ins0, ap0, a0 = (st + ["", "", "", ""])[:4]
name = {"hybrid": "hybrid", "rlonly": "all-RL"}[M]
L = [f"# {tag}: TiltComp insertion, {g} {name} ({datetime.date.today().isoformat()})", "",
     f"**Status:** {rd(f'{O}/status.txt') or 'running / not finished'}", "",
     "User request 12-06 (queue to 12-07 13:00). Same progress rewards as H (gear tilt towards vertical, root xy towards the axle), release rule unchanged "
     f"(4 mm, root z 0.326–0.340, tilt < 10°). Start `{ins0}`; env " + (f"Place-InsertTiltComp-Hybrid{g.capitalize()}-V0 on the adopted planner's cuRobo end states" if M == "hybrid"
     else f"Place-InsertTiltComp-{g.capitalize()}-V0 on the Reorient hand-over states") + "; LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate −0.005. "
     "Selection: held-out top 4 (seed 42) → e2e 42 / 7 / 123 → best → 1001 / 2002; adopted only if the 5-seed mean beats the current one.", ""]
ev = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob(f"{O}/train/evals/ev_ro_*_s42.json")}
if ev: L += ["**Held-out seated (seed 42):** " + ", ".join(f"{k}: {100 * v:.1f} %" if v <= 1 else f"{k}: {v:.1f} %" for k, v in sorted(ev.items())), ""]
tl = [l for l in rd(f"{O}/train/monitor_console.log").splitlines() if "MONITOR" in l]
if tl: L += [f"Last training progress line: `{tl[-1][:160]}`", ""]
cands = sorted({int(m.group(1)) for f in glob.glob(f"{O}/e2e/ft*_s42.pt") for m in [re.search(r"ft(\d+)_s42", f)]})
if cands:
    L += [f"| candidate | {name} e2e seated per seed | mean 42/7/123 | 5-seed mean | confirmation 1001/2002 |", "|---|---|---|---|---|"]
    for k in cands:
        p = f"{O}/e2e/ft{k}"; ps = " / ".join(f"{s}: {sv(p, s):.1f}" for s in S5 if sv(p, s) is not None)
        L.append(f"| model_{k} | {ps} | {f1(mean(p, S3))} | {f1(mean(p, S5))} | {f1(mean(p, SC))} |")
    L.append("")
b = rd(f"{O}/best.txt")
if b and ap0:
    k = re.search(r"model_(\d+)", b).group(1); p = f"{O}/e2e/ft{k}"
    L += [f"**Current ({os.path.basename(ins0)}) vs TiltComp model_{k}:** 5-seed {f1(mean(ap0, S5))} → {f1(mean(p, S5))}; "
          f"확인용 시드 (1001 / 2002) {f1(mean(ap0, SC))} → {f1(mean(p, SC))}.", ""]
if os.path.exists(f"{O}/note.md"): L += [rd(f"{O}/note.md"), ""]
if os.path.exists(f"{O}/compare.md"): L += ["### Comparison (incl. seated by in-hand tilt at the hand-off)", "", rd(f"{O}/compare.md"), ""]
open(f"experiments/2026-12-07_{tag}.md", "w").write("\n".join(L) + "\n"); print(f"experiments/2026-12-07_{tag}.md")
