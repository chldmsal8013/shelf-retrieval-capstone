"""12-03 final comparison: gear (large / medium / small) x method (all-RL / hybrid), from the compare.json files of the 12-03 queue.
usage: python make_final.py <out.md>
Sources (written by experiments/day_1203/stage_1..3.sh): hybrid_v2/compare.json (large), hybrid_medium/compare.json,
hybrid_small/compare.json. Model paths from experiments/day_1203/lib3.sh conventions and the best.txt files."""
import json, os, sys, datetime
E = os.path.expanduser("~/shelf_retrieval/experiments"); LG = "logs/rsl_rl/shelf_retrieval_ur5"
rd = lambda p: open(os.path.join(E, p)).read().strip() if os.path.exists(os.path.join(E, p)) else "?"
def pick(js, key):
    for k, v in js.items():
        if v is not None and k.startswith(key): return k, v
    return None, None
G = {}
LF = "hybrid_v2/compare_v1first.json" if os.path.exists(os.path.join(E, "hybrid_v2/compare_v1first.json")) else "hybrid_v2/compare.json"
for g, f, hk, ak in (("large", LF, "hybrid v2", "all-RL"), ("medium", "hybrid_medium/compare.json", "hybrid v2", "all-RL"),
                     ("small", "hybrid_small/compare.json", "hybrid v2", "all-RL")):
    p = os.path.join(E, f)
    if not os.path.exists(p): G[g] = None; continue
    js = json.load(open(p)); G[g] = dict(all_rl=pick(js, ak), hybrid=pick(js, hk))
MODELS = {
    "large": dict(all_rl=f"carry {LG}/2026-11-28_16-59-28_carryfix3_large/model_8800.pt → Reorient V3 {LG}/2026-12-01_04-20-42_reorient_v3/model_10600.pt → insertion {LG}/2026-11-30_13-55-08_insert_bridge_v0/model_5700.pt",
                  hybrid=f"carry model_8800 (as all-RL) → cuRobo planner v2 (scripts/curobo/hybrid_plan_v2.py, HYB_GEAR=large{', V2_V1FIRST=1' if 'v1first' in LF else ''}) → insertion {LG}/2026-12-02_14-36-46_insert_hybrid/model_9200.pt"),
    "medium": dict(all_rl=f"carry {LG}/2026-11-27_01-35-39_carryfix_medium/model_4600.pt → Reorient-medium {LG}/2026-12-01_16-12-20_reorient_medium/model_14100.pt → insertion {LG}/2026-12-01_20-40-21_insert_medium/model_8800.pt",
                   hybrid=f"carry model_4600 (as all-RL) → cuRobo planner v2 (HYB_GEAR=medium) → insertion {rd('hybrid_medium/best.txt')}"),
    "small": dict(all_rl=f"carry {LG}/2026-11-27_10-26-51_carryfix_small/model_6500.pt → Reorient-small {rd('gear_small/reorient_best.txt')} → insertion {rd('gear_small/insert_best.txt')} (0.5 s opening ramp)",
                  hybrid=f"carry model_6500 (as all-RL) → cuRobo planner v2 (HYB_GEAR=small) → insertion {rd('hybrid_small/best.txt')} (0.5 s opening ramp)"),
}
BL = ("0–15°", "15–30°", "30–60°", "60°+")
L = [f"# Final comparison: all-RL vs cuRobo hybrid, per gear ({datetime.date.today().isoformat()})", "",
     "256 envs × seeds 42 / 7 / 123 / 1001 / 2002 per cell, 12 s episodes, 3-axle base with that gear's axle at (0, 0.62). "
     "Hybrid = RL carry until the gear is held 5 cm off the floor (arm brake) → cuRobo path (gear attached at its actual in-hand pose, ×0.5 speed) → RL insertion with the auto release.", "",
     "| gear | method | **seated, 5-seed mean** | per seed (42 / 7 / 123 / 1001 / 2002) | drop | seated by in-hand at the hand-off " + " / ".join(BL) + " | middle-segment jerk max p50 (rad/s³) | time to seat p50 / p90 (s) | cuRobo plan failures |",
     "|---|---|---|---|---|---|---|---|---|"]
for g in ("large", "medium", "small"):
    if G[g] is None: L.append(f"| {g} | – | missing (stage not finished) | | | | | | |"); continue
    for m, lab in (("all_rl", "all-RL"), ("hybrid", "hybrid")):
        k, r = G[g][m]
        if r is None: L.append(f"| {g} | {lab} | missing | | | | | | |"); continue
        bins = " / ".join(f"{b[0]:.1f}" for b in r["bins"])
        pf = f"{100 * r['nfail'] / max(r['npl'], 1):.1f} %" if "npl" in r else "–"
        L.append(f"| {g} | {lab} | **{r['mean']:.1f} %** | {' / '.join(map(str, r['per']))} | {r['drop']:.1f} % | {bins} % | "
                 f"{r['jerk'][0]:.0f} | {r['tseat'][0]:.2f} / {r['tseat'][1]:.2f} | {pf} |" if "jerk" in r else
                 f"| {g} | {lab} | **{r['mean']:.1f} %** | {' / '.join(map(str, r['per']))} | {r['drop']:.1f} % | {bins} % | – | – | {pf} |")
L += ["", "## Plan failures by reason (hybrid)", ""]
for g in ("large", "medium", "small"):
    if G[g] is None or G[g]["hybrid"][1] is None: continue
    r = G[g]["hybrid"][1]
    if "reasons" in r:
        L.append(f"- **{g}** ({r['nfail']} of {r['npl']} planned): " + ", ".join(f"{k} {v} ({100 * v / max(r['nfail'], 1):.0f} %)" for k, v in r["reasons"].items())
                 + "; by in-hand bin " + " / ".join(f"{100 * a / max(b, 1):.0f} %" for a, b in r["fail_bins"]))
L += ["", "## Models and result files", ""]
for g in ("large", "medium", "small"):
    for m, lab in (("all_rl", "all-RL"), ("hybrid", "hybrid")):
        src = G[g][m][1]["src"] if G[g] and G[g][m][1] else "?"
        L.append(f"- **{g}, {lab}:** {MODELS[g][m]}. Results `{src}_s*.pt` (+ `_hyb.pt`).")
L += ["", "Definitions: seated = the gear root inside the seated band on its axle at any step (pipe_reorient `seated`); drop = drop termination; "
      "middle segment = cuRobo path + settle (hybrid) or the Reorient policy until the switch (all-RL), executed arm jerk = third difference of the joint "
      "positions / dt³; time to seat = first seated step × 0.02 s from the episode start; plan failures = % of hand-offs sent to cuRobo."]
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print("\n".join(L))
