"""COPY of make_final_1206b.py for the 12-07 queue (user request 12-06): reads experiments/day_1207/adopted_*.txt (J-large / J-medium / I-small / J-small
adoptions on top of the 12-06 ones); previous column = the 12-06 table, which is left unchanged (PPT v2 source).
12-06 final comparison (user plan 12-03): gear x method from the results adopted by the 12-06 queue (experiments/day_1206/adopted_*.txt),
next to the 12-03 values (experiments/2026-12-03_final_comparison.md is left as it is).
usage: python make_final_1206.py <out.md>. Runs compare.py per gear (rows all-RL / hybrid) -> experiments/day_1206/F/<gear>.json."""
import json, os, sys, subprocess, datetime
os.chdir(os.path.expanduser("~/shelf_retrieval")); Q = "experiments/day_1207"; os.makedirs(f"{Q}/F", exist_ok=True)
OLD = {"large": (53.9, 57.3), "medium": (44.6, 58.3), "small": (29.3, 31.7)}  # 12-06 final table (all-RL, hybrid)
OLD_ALLRL = {"large": "experiments/hybrid_ft/e2e/rlonly", "medium": "experiments/hybrid_medium/e2e/rlonly", "small": "experiments/hybrid_small/e2e/rlonly"}
def adopted(g):
    a = open(f"{Q}/adopted_{g}.txt").read().split(); return dict(prefix=a[0], planner=a[1], ins=a[2], mean=float(a[3]))
def allrl(g):
    if os.path.exists(f"{Q}/adopted_allrl_{g}.txt"):
        a = open(f"{Q}/adopted_allrl_{g}.txt").read().split(); return dict(prefix=a[0], ins=a[1], changed=True)
    return dict(prefix=OLD_ALLRL[g], ins=None, changed=False)
G = {}
for g in ("large", "medium", "small"):
    h, r = adopted(g), allrl(g)
    subprocess.run(["python3", "experiments/hybrid_gears/compare.py", "--title", g, "--row", f"all-RL={r['prefix']}", "--row", f"hybrid={h['prefix']}",
                    "--json", f"{Q}/F/{g}.json"], stdout=open(f"{Q}/F/{g}.md", "w"), stderr=subprocess.DEVNULL)
    js = json.load(open(f"{Q}/F/{g}.json")); G[g] = dict(h=h, r=r, A=js.get("all-RL"), H=js.get("hybrid"))
BL = ("0–15°", "15–30°", "30–60°", "60°+")
L = [f"# Final comparison (12-07): all-RL vs cuRobo hybrid, per gear ({datetime.date.today().isoformat()})", "",
     "**12-07 queue (user request 12-06):** TiltComp progress rewards on the hybrid insertion (J-large, J-medium, J-small) and on the small all-RL insertion (I-small); adopted only if the 5-seed mean is higher. The previous-value column is the 12-06 table (`2026-12-06_final_comparison.md`, unchanged). Reports `experiments/2026-12-07_*.md`, log `experiments/day_1207/queue.log`.", "",
     "Results adopted by the 12-06 queue (B: fixed planner V2_V1FIRST for medium / small; E: insertion fine-tunes; D5: all-RL fine-tune of the "
     "largest failure stage). A result replaced the 12-03 one only if its 5-seed mean was higher. 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, "
     "12 s episodes. The 12-03 table (`2026-12-03_final_comparison.md`) is unchanged.", "",
     "**계획기: large는 v1-first, medium/small은 v2 (B에서 v1-first가 더 나빠서 유지)** — planner: large v2 + V2_V1FIRST=1; medium / small "
     "v2 (B: v1-first medium 53.7 vs 55.8 %, small 28.7 vs 31.2 %, so v2 kept; `2026-12-03_B_planner_v1first.md`).", "",
     "**확인용 시드 (1001 / 2002) 평균, 하이브리드 삽입 fine-tune (E) 전 → 후** — checkpoints were chosen on 42 / 7 / 123, so the "
     "1001 / 2002 mean alone is the selection-free check:", "",
     "- large (model_9200 → E_large model_12500): 확인용 시드 54.7 → 56.6 %, **확인용 시드에서도 상승** (+1.9).",
     "- medium (model_12000 → E_medium model_15350): 확인용 시드 54.3 → 57.2 %, **확인용 시드에서도 상승** (+2.9).",
     "- small (model_12350 → E_small_b model_14750): 확인용 시드 29.9 → 29.9 %, **변화 없음** (the +0.5 point 5-seed gain comes from the selection seeds).", "",
     "| gear | method | **seated, 5-seed mean** | 12-06 value | per seed (42 / 7 / 123 / 1001 / 2002) | drop | seated by in-hand at the hand-off " + " / ".join(BL)
     + " | middle-segment jerk max p50 (rad/s³) | time to seat p50 / p90 (s) | cuRobo plan failures |", "|---|---|---|---|---|---|---|---|---|---|"]
for g in ("large", "medium", "small"):
    for lab, r, old in (("all-RL", G[g]["A"], OLD[g][0]), ("hybrid", G[g]["H"], OLD[g][1])):
        if r is None: L.append(f"| {g} | {lab} | missing | {old:.1f} % | | | | | | |"); continue
        bins = " / ".join(f"{b[0]:.1f}" for b in r["bins"]); pf = f"{100 * r['nfail'] / max(r['npl'], 1):.1f} %" if "npl" in r else "–"
        j = f"{r['jerk'][0]:.0f}" if "jerk" in r else "–"; ts = f"{r['tseat'][0]:.2f} / {r['tseat'][1]:.2f}" if "tseat" in r else "–"
        ch = " (changed)" if abs(r["mean"] - old) > 0.05 else ""
        L.append(f"| {g} | {lab} | **{r['mean']:.1f} %**{ch} | {old:.1f} % | {' / '.join(map(str, r['per']))} | {r['drop']:.1f} % | {bins} % | {j} | {ts} | {pf} |")
L += ["", "## Models", ""]
for g in ("large", "medium", "small"):
    h, r = G[g]["h"], G[g]["r"]
    L.append(f"- **{g}, all-RL:** " + (f"insertion replaced by `{r['ins']}` (D5 / H / I)" if r["changed"] else "as 12-03") + f"; results `{r['prefix']}_s*.pt`.")
    L.append(f"- **{g}, hybrid:** planner v2{' + V2_V1FIRST=1' if h['planner'] == 'v1f' else ''}, insertion `{h['ins']}`; results `{h['prefix']}_s*.pt`.")
L += ["", "Reports of the 12-06 queue: `experiments/*_B_planner_v1first.md`, `*_E_small.md`, `*_E_large.md`, `*_E_medium.md`, "
      "`*_allrl_failure_stages.md`, `*_D5_allrl_large_insert_ft.md`, `*_release_sweep.md`, `*_H_tiltcomp_large.md`, `*_I_tiltcomp_gears.md` (if run); log `experiments/day_1206/queue.log`.", "",
      "Definitions as the 12-03 table (seated at any step; drop termination; middle segment = cuRobo path + settle or Reorient; time to seat from the episode start)."]
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print("\n".join(L))
