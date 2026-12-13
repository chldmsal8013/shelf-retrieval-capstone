"""Report for stage J (12-04, conditional, after I): TiltComp insertion for the small hybrid. Writes experiments/<today>_J_tiltcomp_hybrid_small.md
from experiments/day_1206/J/gate.txt, status.txt, start.txt, train/evals, e2e, compare.md."""
import os, re, glob, json, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); O = "experiments/day_1206/J"; SEEDS = (42, 7, 123, 1001, 2002)
seat = lambda f: 100 * float(torch.load(f, weights_only=False)["seated"].float().mean())
rd = lambda f: open(f).read().strip() if os.path.exists(f) else None
gate = rd(f"{O}/gate.txt") or "not evaluated (stage J did not run)"
L = [f"# J: TiltComp insertion for the small hybrid ({datetime.date.today().isoformat()})", "",
     "Conditional stage after I (user request 12-04): same gate as I (H's best candidate >= +2.0 points over the large all-RL result "
     "adopted before H, 42 / 7 / 123 mean). Env Place-InsertTiltComp-HybridSmall-V0 (`config/ur5/tiltcomp_hybrid_env_cfg.py`) = "
     "InsertFromHybrid-Small-V0 + the tilt / axis-distance progress rewards of Place-InsertTiltComp-Large-V0. Start: the adopted small "
     "hybrid insertion (E_small_b model_14750, 31.7 %); states: v2 planner cuRobo ends (experiments/hybrid_small/record); LR 2e-5 fixed, "
     "up to 6 h. Selection and adoption as the E stages. Script `experiments/day_1206/stage_J.sh`.", "",
     f"**Gate:** {gate}", ""]
if gate.startswith("run"):
    L += [f"**Status:** {rd(f'{O}/status.txt') or '진행 중 / not reached'}", ""]
    if rd(f"{O}/start.txt"): L += [f"Start model / adopted value at the start: `{rd(f'{O}/start.txt')}`", ""]
    ev = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob(f"{O}/train/evals/ev_ro_*_s42.json")}
    if ev: L += ["Held-out seated (seed 42): " + ", ".join(f"{k}: {v:.1f} %" for k, v in sorted(ev.items())), ""]
    c = {}
    for f in glob.glob(f"{O}/e2e/ft*_s42.pt"):
        k = int(re.search(r"ft(\d+)_s42", f).group(1)); c[k] = {s: seat(f"{O}/e2e/ft{k}_s{s}.pt") for s in SEEDS if os.path.exists(f"{O}/e2e/ft{k}_s{s}.pt")}
    if c:
        L += ["| candidate | hybrid e2e seated per seed | mean 42/7/123 | mean 1001/2002 | 5-seed mean |", "|---|---|---|---|---|"]
        for k, r in sorted(c.items()):
            m3 = [r[s] for s in (42, 7, 123) if s in r]; mc = [r[s] for s in (1001, 2002) if s in r]
            L.append(f"| model_{k} | {' / '.join(f'{s}: {v:.1f}' for s, v in r.items())} | {sum(m3) / max(len(m3), 1):.1f} % | "
                     f"{f'{sum(mc) / 2:.1f} %' if len(mc) == 2 else '–'} | {f'{sum(r.values()) / 5:.1f} %' if len(r) == 5 else '–'} |")
        L.append("")
    if os.path.exists(f"{O}/compare.md"): L += [open(f"{O}/compare.md").read().strip(), ""]
else:
    L += ["Stage J skipped for the reason above; the small hybrid stays as adopted (E_small_b model_14750).", ""]
out = f"experiments/{datetime.date.today().isoformat()}_J_tiltcomp_hybrid_small.md"
open(out, "w").write("\n".join(L) + "\n"); print(out)
