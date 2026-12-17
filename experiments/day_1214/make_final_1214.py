"""12-14 final comparison (user 12-16: "1,2,3번 다 해줘", item 1): gear x method from the results adopted up to now
(experiments/day_1214/adopted_*.txt = 12-09 state + 12-11 S2/R2/FI2 (small) + 12-14 hybrid hand-off fix (medium) + the 12-16 queue's
RM stage if it was adopted). Earlier tables are unchanged. Re-run after the queue: python make_final_1214.py <out.md>."""
import json, os, sys, subprocess, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); Q = "experiments/day_1214"; os.makedirs(f"{Q}/F", exist_ok=True)
OLD = {}
for g in ("large", "medium", "small"):
    j = json.load(open(f"experiments/day_1208/F/{g}.json")); OLD[g] = (j["all-RL"]["mean"], j["hybrid"]["mean"])
rd = lambda f: open(f).read().split()
def sv(p, ss): return sum(100 * float(torch.load(f"{p}_s{s}.pt", weights_only=False)["seated"].float().mean()) for s in ss) / len(ss)
G = {}
for g in ("large", "medium", "small"):
    h, r = rd(f"{Q}/adopted_{g}.txt"), rd(f"{Q}/adopted_allrl_{g}.txt")
    subprocess.run(["python3", "experiments/hybrid_gears/compare.py", "--title", g, "--row", f"all-RL={r[0]}", "--row", f"hybrid={h[0]}",
                    "--json", f"{Q}/F/{g}.json"], stdout=open(f"{Q}/F/{g}.md", "w"), stderr=subprocess.DEVNULL)
    js = json.load(open(f"{Q}/F/{g}.json")); G[g] = dict(h=h, r=r, A=js["all-RL"], H=js["hybrid"], cA=sv(r[0], (1001, 2002)), cH=sv(h[0], (1001, 2002)))
f1 = lambda x: f"{x:.1f} %"
L = [f"# Final comparison (12-14): all-RL vs cuRobo hybrid, per gear ({datetime.date.today().isoformat()})", "",
     "Results adopted up to now (`experiments/day_1214/adopted_*.txt`). A result replaced the previous one only if its 5-seed mean was higher "
     "(chosen on 42 / 7 / 123, checked on 1001 / 2002). 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, 12 s episodes, release rule 10° / 0.326. "
     "Earlier tables (12-07 = capstone deck v3b, 12-09) are unchanged. The medium hybrid chain uses the 12-14 hand-off rule (lift held 10 steps).", "",
     "| gear | all-RL 12-09 → **12-14** | hybrid 12-09 → **12-14** | gap (hybrid − all-RL) 12-09 → 12-14 | 확인용 1001 / 2002: all-RL / hybrid |", "|---|---|---|---|---|"]
for g in ("large", "medium", "small"):
    a, b = G[g]["A"]["mean"], G[g]["H"]["mean"]; oa, ob = OLD[g]
    L.append(f"| {g} | {f1(oa)} → **{f1(a)}** | {f1(ob)} → **{f1(b)}** | {ob - oa:+.1f} → **{b - a:+.1f} %p** | {f1(G[g]['cA'])} / {f1(G[g]['cH'])} |")
mA = sum(G[g]["A"]["mean"] for g in G) / 3; mH = sum(G[g]["H"]["mean"] for g in G) / 3
L += [f"| **mean** | **{f1(mA)}** | **{f1(mH)}** | **{mH - mA:+.1f} %p** | |", "",
      "## Changes after 12-09", "",
      "| stage | what | result |", "|---|---|---|",
      "| S2 (12-11) | small carry, upright grasp round 2 (in-hand > 45° cost doubled, LR 1e-5) | hand-off < 60°: 60.7 → 68.4 % (gate only, then refits below) |",
      "| R2 (12-11) | small Reorient refit to the S2 carry | **adopted**: all-RL 45.8 → 53.4 % (확인용 44.5 → 53.5 %) |",
      "| FI2 (12-11) | small hybrid insertion refit to the S2 carry | **adopted**: hybrid 47.3 → 53.4 % (확인용 45.3 → 52.2 %) |",
      "| regrasp v1 / v2 (12-09/10) | put a badly held gear down and grasp it again (16 s episodes) | not adopted: best +2.3 %p, cuRobo cannot turn most 60°+ grasps flat |",
      "| hand-off fix (12-14) | hybrid hand-off only after the lift held 10 steps | **adopted for medium**: 59.9 → 64.8 % (same-code rerun as baseline; 확인용 58.0 → 64.8 %); large / small −0.7 / −0.9 %p |",
      "| grip test (12-14) | eval-only finger stiffness × 3 / friction 1.0 | all lower (policies trained with the original gripper) |",
      *([f"| RM (12-16) | all-RL medium Reorient with stronger drop / slip penalties | {open(Q + '/RM/status.txt').read().strip()} |"] if os.path.exists(Q + "/RM/status.txt") else []),
      *([f"| GF (12-16) | hybrid medium insertion trained with gripper friction 1.0 (simulated gripper changed; not in this table) | {open(Q + '/GF/status.txt').read().strip()} |"] if os.path.exists(Q + "/GF/status.txt") else []), "",
      "## Adopted policies", "", "| gear | carry | hybrid planner / insertion | all-RL Reorient / insertion |", "|---|---|---|---|"]
CAR = {"large": "CarryFix3 model_8800", "medium": "CarryFix model_4600", "small": "S2 `2026-12-11_02-13-10_carry_upright_small2/model_13000`"}
RO = {"large": "V3 model_10600", "medium": (f"`{open(Q + '/reorient_medium.txt').read().strip().split('shelf_retrieval_ur5/')[-1]}`" if os.path.exists(Q + "/reorient_medium.txt") else "medium Reorient model_14100"), "small": "`2026-12-11_08-14-36_reorient_small_sg2/model_22000`"}
for g in ("large", "medium", "small"):
    L.append(f"| {g} | {CAR[g]} | {G[g]['h'][1]} / `{G[g]['h'][2].split('shelf_retrieval_ur5/')[-1]}` | {RO[g]} / `{G[g]['r'][1].split('shelf_retrieval_ur5/')[-1]}` |")
L += ["", "## Per gear (compare.py: success per seed, drops, in-hand bins at the hand-off, jerk, time to seat, plan failures)", ""]
for g in ("large", "medium", "small"): L += [open(f"{Q}/F/{g}.md").read(), ""]
L += ["Reports: `2026-12-11_S2_grasp.md`, `2026-12-11_R2_small.md`, `2026-12-11_FI2_hybrid.md`, `2026-12-10_regrasp_v2bc.md`, `2026-12-13_goodgrasp_failures.md`, `2026-12-14_hoff_fix.md`, `2026-12-14_grip_test.md`, `2026-12-14_RM.md`, `2026-12-14_GF.md`; log `experiments/day_1214/queue.log`."]
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print(sys.argv[1])
