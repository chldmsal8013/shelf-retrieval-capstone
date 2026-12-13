"""Short report for stage B (user item 1, 12-03 plan): medium / small hybrid with planner v2 + V2_V1FIRST=1, same insertion models.
Writes experiments/<today>_B_planner_v1first.md from experiments/day_1206/B/<gear>/compare.{json,md} and planner_<gear>.txt."""
import json, os, datetime
Q = os.path.expanduser("~/shelf_retrieval/experiments/day_1206/B"); E = os.path.expanduser("~/shelf_retrieval/experiments")
pick = lambda js, key: next((v for k, v in js.items() if v and k.startswith(key)), None)
pf = lambda r: f"{100 * r['nfail'] / max(r['npl'], 1):.1f} % ({r['nfail']} / {r['npl']})" if r and "npl" in r else "–"
L = [f"# B: medium / small hybrid with the fixed planner (V2_V1FIRST=1) ({datetime.date.today().isoformat()})", "",
     "User item 1 (12-03 plan). Planner v2 with v1-first goals (as large stage 4, 12-03), insertion unchanged (medium model_12000, small "
     "model_12350), 256 envs × seeds 42 / 7 / 123 / 1001 / 2002. Rule: the v1-first planner is adopted for a gear only if its 5-seed mean is "
     "higher than the current v2 value. Script `experiments/day_1206/stage_B.sh`.", "",
     "| gear | v2 (current): seated 5-seed / plan failures | v1-first: seated 5-seed / plan failures | per seed v1-first (42 / 7 / 123 / 1001 / 2002) | insertion from REACHED v2 → v1-first | adopted planner |",
     "|---|---|---|---|---|---|"]
for g in ("medium", "small"):
    f = os.path.join(Q, g, "compare.json")
    if not os.path.exists(f): L.append(f"| {g} | missing | | | | |"); continue
    js = json.load(open(f)); a = pick(js, "hybrid v2 v1-first"); b = pick(js, "hybrid v2 +")
    pl = open(os.path.join(Q, f"planner_{g}.txt")).read().strip() if os.path.exists(os.path.join(Q, f"planner_{g}.txt")) else "?"
    if a is None or b is None:
        ms = lambda r: "missing" if r is None else "%.1f %%" % r["mean"]
        L.append(f"| {g} | {ms(b)} | {ms(a)} | | | {pl} |"); continue
    L.append(f"| {g} | {b['mean']:.1f} % / {pf(b)} | {a['mean']:.1f} % / {pf(a)} | {' / '.join(map(str, a['per']))} | "
             f"{b.get('ins_reach', float('nan')):.1f} → {a.get('ins_reach', float('nan')):.1f} % | **{'v1-first' if pl == 'v1f' else 'v2 (kept)'}** |")
L += ["", "Plan failure reasons and the full metric tables:", ""]
for g in ("medium", "small"):
    f = os.path.join(Q, g, "compare.md")
    if os.path.exists(f): L += [open(f).read().strip(), ""]
out = os.path.join(E, f"{datetime.date.today().isoformat()}_B_planner_v1first.md")
open(out, "w").write("\n".join(L) + "\n"); print(out)
