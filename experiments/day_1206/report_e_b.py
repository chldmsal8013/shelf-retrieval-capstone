"""COPY of report_e.py for E-small-b (12-03): recipe line LR 2e-5, 3 h max. Short report after each E fine-tune (user items 2-4, 12-03 plan). Writes experiments/<today>_<tag>.md.
usage: python report_e.py <tag> <gear> <out dir> <start run/ckpt> <states dir> <adopted mean before> <adopted insertion before>"""
import sys, os, re, glob, json, datetime, torch
tag, g, O, START, SD, AM, AI = sys.argv[1:8]
E = os.path.expanduser("~/shelf_retrieval/experiments"); Q = os.path.join(E, "day_1206")
seat = lambda f: float(torch.load(f, weights_only=False)["seated"].float().mean()) * 100
ad = open(os.path.join(Q, f"adopted_{g}.txt")).read().split()
ev = {int(re.search(r"ev_ro_(\d+)_s42", f).group(1)): json.load(open(f))["seated"] for f in glob.glob(f"{O}/train/evals/ev_ro_*_s42.json")}
cands = {}
for f in glob.glob(f"{O}/e2e/ft*_s42.pt"):
    k = int(re.search(r"ft(\d+)_s42", f).group(1)); S = [s for s in (42, 7, 123, 1001, 2002) if os.path.exists(f"{O}/e2e/ft{k}_s{s}.pt")]
    cands[k] = {s: seat(f"{O}/e2e/ft{k}_s{s}.pt") for s in S}
best = open(f"{O}/best.txt").read().strip() if os.path.exists(f"{O}/best.txt") else "?"
prog = open(f"{O}/train/progress.log").read().strip().splitlines()[-1][:200] if os.path.exists(f"{O}/train/progress.log") else "?"
states = {n: len(torch.load(f"{SD}/{n}.pt", weights_only=False)["q"]) for n in ("train", "test") if os.path.exists(f"{SD}/{n}.pt")}
L = [f"# {tag}: {g} hybrid insertion fine-tune ({datetime.date.today().isoformat()})", "",
     f"- **Start:** `{START}`. **States:** `{SD}` (train {states.get('train', '?')} / held-out {states.get('test', '?')} cuRobo-end states, seeds 9001-9010 / 9011-9012).",
     f"- **Recipe:** `train_insert_from` (LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate -0.005, 3 h max). Last progress line: `{prog}`.",
     f"- **Held-out seated (seed 42), every 500 iterations:** " + ", ".join(f"{k}: {v:.1f} %" for k, v in sorted(ev.items())), "",
     "| candidate | hybrid e2e seated per seed | mean 42/7/123 | 5-seed mean |", "|---|---|---|---|"]
for k, r in sorted(cands.items()):
    m3 = sum(r[s] for s in (42, 7, 123) if s in r) / max(1, sum(1 for s in (42, 7, 123) if s in r)); m5 = sum(r.values()) / 5 if len(r) == 5 else None
    L.append(f"| model_{k} | {' / '.join(f'{s}: {v:.1f}' for s, v in r.items())} | {m3:.1f} % | {f'{m5:.1f} %' if m5 is not None else '–'} |")
L += ["", f"- **Best (3-seed):** `{best}`. **Adopted before:** {AI}, {float(AM):.1f} %. **Adopted now:** `{ad[2]}` ({float(ad[3]):.1f} %, planner {ad[1]})"
      + (" → **changed** (this fine-tune adopted)" if best != "?" and ad[2] == best else " → unchanged (this fine-tune not adopted)") + ".", ""]
if os.path.exists(f"{O}/compare.md"): L += [open(f"{O}/compare.md").read().strip(), ""]
out = os.path.join(E, f"{datetime.date.today().isoformat()}_{tag}.md")
open(out, "w").write("\n".join(L) + "\n"); print(out)
