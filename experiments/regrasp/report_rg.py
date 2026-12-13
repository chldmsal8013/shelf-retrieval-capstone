"""12-09 regrasp v1 report -> experiments/2026-12-09_regrasp_v1.md (queue_rg.sh)."""
import os, glob, torch, datetime
os.chdir(os.path.expanduser("~/shelf_retrieval")); O = "experiments/regrasp/runs"
def ld(f): return torch.load(f, weights_only=False) if os.path.exists(f) else None
def sv(f): d = ld(f); return None if d is None else 100 * float(d["seated"].float().mean())
f1 = lambda x: "–" if x is None else f"{x:.1f} %"
G = open(f"{O}/gate.txt").read().strip() if os.path.exists(f"{O}/gate.txt") else None
L = [f"# Regrasp v1: put the gear down and let the carry policy grasp it again ({datetime.date.today().isoformat()})", "",
     "small hybrid, adopted 12-09 chain (S-grasp carry model_9000, v2 planner, FI_hybrid insertion model_17500), **16 s episodes for both** "
     "(user decision 12-09). Regrasp: if the in-hand angle at the carry hand-off is ≥ gate, no cuRobo plan; the gripper opens for 0.5 s (gear "
     "drops onto the shelf floor), then the same carry policy grasps again (max 1 regrasp per env). Design: `2026-12-09_regrasp_design.md` "
     "(v1 uses the carry policy instead of a scripted top-down grasp). Code: `experiments/regrasp/` (patch on hybrid_pipe.py, no existing file changed).", "",
     "| seed | baseline 16 s | regrasp gate 60 | regrasp gate 45 |", "|---|---|---|---|"]
for s in (42, 7, 123, 1001, 2002):
    L.append(f"| {s} | {f1(sv(f'{O}/base16_s{s}.pt'))} | {f1(sv(f'{O}/rg60_s{s}.pt'))} | {f1(sv(f'{O}/rg45_s{s}.pt'))} |")
if G:
    S = (42, 7, 123, 1001, 2002); b = [sv(f"{O}/base16_s{s}.pt") for s in S]; r = [sv(f"{O}/rg{G}_s{s}.pt") for s in S]
    if None not in b + r:
        L += ["", f"**5-seed mean:** baseline {sum(b)/5:.1f} % → regrasp gate {G} {sum(r)/5:.1f} % ({sum(r)/5 - sum(b)/5:+.1f} %p); "
              f"확인용 1001 / 2002: {(b[3]+b[4])/2:.1f} → {(r[3]+r[4])/2:.1f} %. 12 s adopted value 47.3 % for reference."]
L += ["", "### Regrasp counts (per run)", "", "```"]
for f in sorted(glob.glob(f"{O}/*.out")):
    for line in open(f, errors="ignore"):
        if line.startswith("REGRASP tried") or line.startswith("RESULT seated"): L.append(os.path.basename(f)[:-4] + ": " + line.strip()[:220])
L += ["```", "", "Log: `experiments/regrasp/queue.log`."]
open("experiments/2026-12-09_regrasp_v1.md", "w").write("\n".join(L) + "\n")
