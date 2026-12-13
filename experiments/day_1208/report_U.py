"""12-07 evening upright-grasp report -> experiments/2026-12-08_U_<gear>.md (stage_U.sh). usage: python report_U.py <medium|large>"""
import os, sys, glob, re, json, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); G = sys.argv[1]; O = f"experiments/day_1208/U_{G}"
rd = lambda f: open(f).read().strip() if os.path.exists(f) else ""
S5, S3, SC = (42, 7, 123, 1001, 2002), (42, 7, 123), (1001, 2002)
def sv(p, s):
    f = f"{p}_s{s}.pt"; return 100 * float(torch.load(f, weights_only=False)["seated"].float().mean()) if os.path.exists(f) else None
def mean(p, ss):
    v = [sv(p, s) for s in ss]; return None if not p or any(x is None for x in v) else sum(v) / len(v)
f1 = lambda x: "–" if x is None else f"{x:.1f} %"
BINS = ((0, 15), (15, 30), (30, 60), (60, 181))
def handoff(f):  # % of envs handed off, and the in-hand distribution of the handed-off ones (% per bin)
    d = torch.load(f, weights_only=False); H = d["t_hand"] >= 0; ih = d["hand"][:, 3]; n = max(int(H.sum()), 1)
    return 100 * float(H.float().mean()), [100 * int((H & (ih >= a) & (ih < b)).sum()) / n for a, b in BINS], 100 * float((H & (ih < 60)).float().mean())
st = rd(f"{O}/start.txt").split() + [""] * 8; C0, HP, HI, HA, RP, RI, RA = st[:7]
L = [f"# Upright grasp: {G} carry fine-tune for a straight grasp ({datetime.date.today().isoformat()})", "", f"**Status:** {rd(f'{O}/status.txt') or 'running / not finished'}", "",
     "User request 12-07 evening (the small S-grasp recipe for medium / large). Env `config/ur5/grasp_upright_ml_env_cfg.py` = the gear's CarryFix env + extra in-hand cost above 45° "
     "(−1.5 × clamp((angle − 45°) / 45°, 0, 1) while held and lifted) + knock-over cost (−0.5 per step while the gear is not held, on the floor and tilted > 30°). "
     f"Start `{C0}`, LR 2e-5 fixed, entropy 0.005, 256 envs, action_rate −0.005, training 4 h. Candidates: hand-off only runs (seed 42) every 500 iterations "
     "(start checkpoint excluded), score = % handed off with < 60° in hand; top 2 → e2e 42 / 7 / 123 in both chains → best per chain → 1001 / 2002; "
     "adopted per chain only if the 5-seed mean is higher. Evaluation keeps the gear's CarryFix id (same observations). Knock-over floor z 0.25 (small 0.23).", ""]
tl = re.findall(r"Learning iteration (\d+)/", open(f"{O}/train/train_console.log", errors="ignore").read()) if os.path.exists(f"{O}/train/train_console.log") else []
if tl: L += [f"Training: iterations {tl[0]} → {tl[-1]} (run `{rd(f'{O}/run.txt')}`).", ""]
L += ["### Hand-off (seed 42): handed off, in-hand angle at the hand-off", "", "| carry | handed off | 0–15° | 15–30° | 30–60° | 60°+ | handed off with < 60° (score) |", "|---|---|---|---|---|---|---|"]
if HP and os.path.exists(f"{HP}_s42.pt"):
    h, b, sc = handoff(f"{HP}_s42.pt"); L.append(f"| {os.path.basename(C0)[:-3]} (current, hybrid e2e seed 42) | {h:.1f} % | " + " | ".join(f"{x:.1f} %" for x in b) + f" | {sc:.1f} % |")
for f in sorted(glob.glob(f"{O}/rec/c*_s42.pt"), key=lambda x: int(re.search(r"c(\d+)_s42", x).group(1))):
    k = re.search(r"c(\d+)_s42", f).group(1); h, b, sc = handoff(f); L.append(f"| model_{k} | {h:.1f} % | " + " | ".join(f"{x:.1f} %" for x in b) + f" | {sc:.1f} % |")
L.append("")
for ch, P0, A0 in (("hybrid", HP, HA), ("rlonly", RP, RA)):
    name = f"hybrid ({st[7]} planner)" if ch == "hybrid" else "all-RL (Reorient + all-RL insertion)"
    ks = sorted({re.search(rf"{ch}_c(\d+)_s42", f).group(1) for f in glob.glob(f"{O}/e2e/{ch}_c*_s42.pt")})
    L += [f"### {name}", "", f"Current: 5 seeds {f1(mean(P0, S5))}, 확인용 시드 (1001 / 2002) {f1(mean(P0, SC))}.", ""]
    if ks:
        L += ["| carry | 42 / 7 / 123 | 5-seed mean | 확인용 1001 / 2002 |", "|---|---|---|---|"]
        for k in ks:
            p = f"{O}/e2e/{ch}_c{k}"; L.append(f"| model_{k} | {f1(mean(p, S3))} | {f1(mean(p, S5))} | {f1(mean(p, SC))} |")
        L.append("")
    if os.path.exists(f"{O}/compare_{ch}.md"): L += ["Comparison incl. seated by in-hand angle at the hand-off (n = handed-off episodes per bin):", "", rd(f"{O}/compare_{ch}.md"), ""]
open(f"experiments/2026-12-08_U_{G}.md", "w").write("\n".join(L) + "\n"); print(f"experiments/2026-12-08_U_{G}.md")
