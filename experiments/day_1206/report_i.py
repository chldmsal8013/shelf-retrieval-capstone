"""Report for stage I (12-03, conditional on H): TiltComp insertion for medium / small all-RL. Writes experiments/<today>_I_tiltcomp_gears.md
from experiments/day_1206/I/gate.txt, status_<gear>.txt and per gear train/evals, e2e, compare.md."""
import os, re, glob, json, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); Q = "experiments/day_1206"; O = f"{Q}/I"; SEEDS = (42, 7, 123, 1001, 2002)
seat = lambda f: 100 * float(torch.load(f, weights_only=False)["seated"].float().mean())
rd = lambda f: open(f).read().strip() if os.path.exists(f) else None
gate = rd(f"{O}/gate.txt") or "not evaluated (stage I did not run)"
L = [f"# I: TiltComp insertion for medium / small all-RL ({datetime.date.today().isoformat()})", "",
     "Conditional stage after H (user request 12-03): runs only if H's best candidate beats the large all-RL result adopted before H by "
     ">= +2.0 points on the 42 / 7 / 123 mean. Same tilt / axis-distance progress rewards as Place-InsertTiltComp-Large-V0 "
     "(Place-InsertTiltComp-Medium-V0 / -Small-V0, `config/ur5/tiltcomp_gears_env_cfg.py`); start: each gear's current all-RL insertion "
     "(medium model_8800, small model_9000; 45 inputs, so no first-layer change) on its Reorient hand-over states "
     "(experiments/gear_<g>/record/switch_train.pt, held-out switch_test.pt), LR 2e-5 fixed, up to 8 h per gear, medium first. "
     "Selection and adoption as D5 / H. Script `experiments/day_1206/stage_I.sh`.", "",
     f"**Gate:** {gate}", ""]
if gate.startswith("run"):
    for g in ("medium", "small"):
        D = f"{O}/{g}"; L += [f"## {g}", "", f"**Status:** {rd(f'{O}/status_{g}.txt') or '진행 중 / not reached'}", ""]
        ev = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob(f"{D}/train/evals/ev_ro_*_s42.json")}
        if ev: L += ["Held-out seated (seed 42): " + ", ".join(f"{k}: {v:.1f} %" for k, v in sorted(ev.items())), ""]
        c = {}
        for f in glob.glob(f"{D}/e2e/ft*_s42.pt"):
            k = int(re.search(r"ft(\d+)_s42", f).group(1)); c[k] = {s: seat(f"{D}/e2e/ft{k}_s{s}.pt") for s in SEEDS if os.path.exists(f"{D}/e2e/ft{k}_s{s}.pt")}
        if c:
            L += ["| candidate | all-RL e2e seated per seed | mean 42/7/123 | 5-seed mean |", "|---|---|---|---|"]
            for k, r in sorted(c.items()):
                m3 = [r[s] for s in (42, 7, 123) if s in r]
                L.append(f"| model_{k} | {' / '.join(f'{s}: {v:.1f}' for s, v in r.items())} | {sum(m3) / max(len(m3), 1):.1f} % | {f'{sum(r.values()) / 5:.1f} %' if len(r) == 5 else '–'} |")
            L.append("")
        if os.path.exists(f"{D}/compare.md"): L += [open(f"{D}/compare.md").read().strip(), ""]
else:
    L += ["Stage I skipped for both gears for the reason above; medium / small all-RL results stay as before.", ""]
out = f"experiments/{datetime.date.today().isoformat()}_I_tiltcomp_gears.md"
open(out, "w").write("\n".join(L) + "\n"); print(out)
