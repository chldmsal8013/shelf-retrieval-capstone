"""Short report for stage H (user item ②, 12-03): TiltComp insertion fine-tune, large all-RL. Writes experiments/<today>_H_tiltcomp_large.md.
usage: python report_h.py <done|partial|notstarted|smokefail> <training hours allowed>"""
import os, re, glob, json, sys, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); Q = "experiments/day_1206"; O = f"{Q}/H"; st, H = sys.argv[1], sys.argv[2]
SEEDS = (42, 7, 123, 1001, 2002)
seat = lambda f: 100 * float(torch.load(f, weights_only=False)["seated"].float().mean())
def m5(pre):
    fs = [f"{pre}_s{s}.pt" for s in SEEDS]; return sum(seat(f) for f in fs) / 5 if all(os.path.exists(f) for f in fs) else None
STATUS = {"done": "finished", "partial": "**진행 중 (in progress)**: the 5-seed evaluation did not finish before 12-06 20:00",
          "notstarted": "**진행 중 (in progress)**: not started, the 5-seed evaluation could not have finished before 12-06 20:00",
          "smokefail": "stopped: the smoke test failed (`experiments/day_1206/H/smoke/smoke.log`)"}[st]
L = [f"# H: large all-RL insertion with wrist tilt compensation (Place-InsertTiltComp-Large-V0) ({datetime.date.today().isoformat()})", "",
     f"**Status:** {STATUS}.", "",
     "User item ② (12-03). Diagnosis: 67 % of the large all-RL insertion-stage failures never met the auto-release condition, 93 % of "
     "those with the gear tilted ≥ 10° in the hand. Env = Place-InsertFromBridge-Large-V0 (release rule unchanged: 4 mm, root z "
     "0.326-0.340, tilt < 10°) + progress rewards for the gear axis turning towards vertical (1500 × Δ(1 - min(tilt, 60°) / 60°)) and "
     "the gear root moving towards the axle axis (1000 × Δ(1 - min(xy, 20 mm) / 20 mm)). The gear axis (tilt vector) was already "
     "observation 42-44, so model_5700 loads unchanged. Start: model_5700; states: Reorient V3 hand-overs (insert_mix/record/ro_train.pt, "
     f"held-out ro_test.pt); LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate -0.005, training limit {H} h (8 h max). "
     "Code: `config/ur5/tiltcomp_env_cfg.py`, `experiments/day_1206/train_tiltcomp.py`, `stage_H.sh`.", ""]
ev = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob(f"{O}/train/evals/ev_ro_*_s42.json")}
if ev: L += ["**Held-out seated (seed 42, ro_test):** " + ", ".join(f"{k}: {v:.1f} %" for k, v in sorted(ev.items())), ""]
if os.path.exists(f"{O}/train/progress.log"):
    L += [f"Last training progress line: `{open(f'{O}/train/progress.log').read().strip().splitlines()[-1][:200]}`", ""]
cands = {}
for f in glob.glob(f"{O}/e2e/ft*_s42.pt"):
    k = int(re.search(r"ft(\d+)_s42", f).group(1)); cands[k] = {s: seat(f"{O}/e2e/ft{k}_s{s}.pt") for s in SEEDS if os.path.exists(f"{O}/e2e/ft{k}_s{s}.pt")}
if cands:
    L += ["| candidate | all-RL e2e seated per seed | mean 42/7/123 | 5-seed mean |", "|---|---|---|---|"]
    for k, r in sorted(cands.items()):
        m3 = [r[s] for s in (42, 7, 123) if s in r]
        L.append(f"| model_{k} | {' / '.join(f'{s}: {v:.1f}' for s, v in r.items())} | {sum(m3) / max(len(m3), 1):.1f} % | {f'{sum(r.values()) / 5:.1f} %' if len(r) == 5 else '–'} |")
    L.append("")
best = open(f"{O}/best.txt").read().strip() if os.path.exists(f"{O}/best.txt") else None
bk = re.search(r"model_(\d+)", best).group(1) if best else None
bm = m5(f"{O}/e2e/ft{bk}") if best else None
d5 = None
if os.path.exists(f"{Q}/D5/best.txt"):
    k = re.search(r"model_(\d+)", open(f"{Q}/D5/best.txt").read()).group(1); d5 = (k, m5(f"{Q}/D5/e2e/ft{k}"))
L += ["**Comparison (all-RL large, seated 5-seed mean):**", "",
      f"- model_5700 (12-03 final): {m5('experiments/hybrid_ft/e2e/rlonly'):.1f} %",
      f"- D5 release-style fine-tune: " + (f"model_{d5[0]} {d5[1]:.1f} %" if d5 and d5[1] is not None else "not run / not finished"),
      f"- TiltComp: " + (f"{os.path.basename(best)} {bm:.1f} %" if bm is not None else ("best " + os.path.basename(best) + ", 5 seeds not finished (진행 중)" if best else "no result")), ""]
if os.path.exists(f"{Q}/adopted_allrl_large.txt"):
    a = open(f"{Q}/adopted_allrl_large.txt").read().split(); L += [f"Adopted all-RL large insertion now: `{a[1]}` ({float(a[2]):.1f} %).", ""]
if os.path.exists(f"{O}/compare.md"): L += [open(f"{O}/compare.md").read().strip(), ""]
out = f"experiments/{datetime.date.today().isoformat()}_H_tiltcomp_large.md"
open(out, "w").write("\n".join(L) + "\n"); print(out)
