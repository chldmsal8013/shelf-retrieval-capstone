"""12-09 final comparison (user: "3번 먼저"): gear x method from the results adopted up to 12-09 (experiments/day_1208/adopted_*.txt =
12-07 adoptions + R_small + FI_hybrid; U_medium / U_large / FI_rlonly not adopted). The 12-07 table (capstone deck v3b source) is unchanged.
usage: python make_final_1209.py <out.md>. Runs compare.py per gear -> experiments/day_1208/F/<gear>.{json,md}."""
import json, os, sys, subprocess, datetime, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); Q = "experiments/day_1208"; os.makedirs(f"{Q}/F", exist_ok=True)
P7 = json.load(open("experiments/day_1207/F/small.json"))  # only for the shape check
OLD = {}
for g in ("large", "medium", "small"):
    j = json.load(open(f"experiments/day_1207/F/{g}.json")); OLD[g] = (j["all-RL"]["mean"], j["hybrid"]["mean"])
rd = lambda f: open(f).read().split()
def sv(p, ss): return sum(100 * float(torch.load(f"{p}_s{s}.pt", weights_only=False)["seated"].float().mean()) for s in ss) / len(ss)
G = {}
for g in ("large", "medium", "small"):
    h, r = rd(f"{Q}/adopted_{g}.txt"), rd(f"{Q}/adopted_allrl_{g}.txt")
    subprocess.run(["python3", "experiments/hybrid_gears/compare.py", "--title", g, "--row", f"all-RL={r[0]}", "--row", f"hybrid={h[0]}",
                    "--json", f"{Q}/F/{g}.json"], stdout=open(f"{Q}/F/{g}.md", "w"), stderr=subprocess.DEVNULL)
    js = json.load(open(f"{Q}/F/{g}.json")); G[g] = dict(h=h, r=r, A=js["all-RL"], H=js["hybrid"], cA=sv(r[0], (1001, 2002)), cH=sv(h[0], (1001, 2002)))
f1 = lambda x: f"{x:.1f} %"
L = [f"# Final comparison (12-09): all-RL vs cuRobo hybrid, per gear ({datetime.date.today().isoformat()})", "",
     "Results adopted up to 12-09 (`experiments/day_1208/adopted_*.txt`). A result replaced the previous one only if its 5-seed mean was higher "
     "(chosen on 42 / 7 / 123, checked on 1001 / 2002). 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, 12 s episodes, release rule 10° / 0.326. "
     "The 12-07 table (`2026-12-07_final_comparison.md`, capstone deck v3b) is unchanged.", "",
     "| gear | all-RL 12-07 → **12-09** | hybrid 12-07 → **12-09** | gap (hybrid − all-RL) 12-07 → 12-09 | 확인용 1001 / 2002: all-RL / hybrid |", "|---|---|---|---|---|"]
for g in ("large", "medium", "small"):
    a, b = G[g]["A"]["mean"], G[g]["H"]["mean"]; oa, ob = OLD[g]
    L.append(f"| {g} | {f1(oa)} → **{f1(a)}** | {f1(ob)} → **{f1(b)}** | {ob - oa:+.1f} → **{b - a:+.1f} %p** | {f1(G[g]['cA'])} / {f1(G[g]['cH'])} |")
mA = sum(G[g]["A"]["mean"] for g in G) / 3; mH = sum(G[g]["H"]["mean"] for g in G) / 3
L += [f"| **mean** | **{f1(mA)}** | **{f1(mH)}** | **{mH - mA:+.1f} %p** | |", "",
      "## Changes after 12-07 (small only)", "",
      "| stage | what | result |", "|---|---|---|",
      "| S-grasp (12-07) | small carry fine-tuned to grasp straight (extra in-hand > 45° cost, knock-over cost) | adopted both chains: hybrid 31.7 → 43.5 %, all-RL 29.3 → 33.3 % (in the 12-07 table) |",
      "| R_small (12-08) | small Reorient fine-tuned on the hand-off states of the S-grasp carry (LR 5e-5, 4 h) | **adopted**: all-RL 33.3 → 45.8 % (확인용 33.6 → 44.5 %), drops 25.1 → 16.6 % |",
      "| FI_rlonly (12-09) | small all-RL insertion fine-tuned on the new Reorient's switch states | not adopted: 43.0 % ≤ 45.8 % |",
      "| FI_hybrid (12-09) | small hybrid insertion fine-tuned on the S-grasp carry's cuRobo end states | **adopted**: hybrid 43.5 → 47.3 % (확인용 42.0 → 45.3 %) |",
      "| U_medium / U_large (12-07/08) | upright grasp for medium / large | not adopted (hand-off was already good; the chain did not take the new grasp) |", "",
      "**Lesson:** after changing a policy, re-fit the next stage on the states the new policy actually hands over (R_small +12.5 %p); without "
      "it the chain can break (U_medium all-RL 44.6 → 8.6 %).", "",
      "## Adopted policies", "", "| gear | carry | hybrid planner / insertion | all-RL Reorient / insertion |", "|---|---|---|---|"]
CAR = {"large": "CarryFix3 model_8800", "medium": "CarryFix model_4600", "small": "S-grasp `2026-12-07_08-28-34_carry_upright_small/model_9000`"}
RO = {"large": "V3 model_10600", "medium": "medium Reorient (unchanged)", "small": "`2026-12-08_21-18-23_reorient_small_sg/model_18800`"}
for g in ("large", "medium", "small"):
    L.append(f"| {g} | {CAR[g]} | {G[g]['h'][1]} / `{G[g]['h'][2].split('shelf_retrieval_ur5/')[-1]}` | {RO[g]} / `{G[g]['r'][1].split('shelf_retrieval_ur5/')[-1]}` |")
L += ["", "## Per gear (compare.py: success per seed, drops, in-hand bins at the hand-off, jerk, time to seat, plan failures)", ""]
for g in ("large", "medium", "small"): L += [open(f"{Q}/F/{g}.md").read(), ""]
L += ["Reports: `2026-12-07_S_grasp.md`, `2026-12-08_U_medium.md`, `2026-12-08_U_large.md`, `2026-12-08_R_small.md`, `2026-12-08_FI_rlonly.md`, `2026-12-08_FI_hybrid.md`; log `experiments/day_1208/queue.log`."]
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print(sys.argv[1])
