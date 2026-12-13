"""12-04 three-gear demo report. usage: python seq3_report.py <run dir> <out.md> <status text> <seed> [<seed> ...]
Reads <run dir>/<gear>_s<seed>.state.pt (seq3_stage.py) and the pipe / hybrid results <gear>_s<seed>.pt / _hyb.pt.
Per env: gears on their axle at the end (0-3), per gear success, whether each stage pushed another gear (>= 30 mm or >= 30 deg),
and per failed gear the stage where it failed. Also writes <run dir>/envs_s<seed>.json (count per env, for picking the video env)."""
import os, sys, json, datetime, collections, torch
D, OUT, STATUS = sys.argv[1], sys.argv[2], sys.argv[3]; SEEDS = [int(x) for x in sys.argv[4:]]
G = ["large", "medium", "small"]
SINGLE = {"large": 57.3, "medium": 58.3, "small": 31.7}  # adopted single-gear hybrid, 5-seed (12-04)
FAILS = ["앞 단계에서 선반 밖으로 밀림", "집기 (들어 올리지 못함)", "cuRobo 계획 실패", "떨어뜨림", "놓은 뒤 실패", "삽입 시간 초과", "꽂은 뒤 다른 기어에 밀려 빠짐"]


def load(seed):
    st = {g: f"{D}/{g}_s{seed}.state.pt" for g in G}
    if not all(os.path.exists(f) for f in st.values()): return None
    S = {g: torch.load(st[g], weights_only=False) for g in G}
    Hy = {g: torch.load(f"{D}/{g}_s{seed}_hyb.pt", weights_only=False) if os.path.exists(f"{D}/{g}_s{seed}_hyb.pt") else {} for g in G}
    return S, Hy


def per_env(S, Hy):
    N = S["large"]["num_envs"]; end = S["small"]["final_seated"]
    cnt = sum(end[g].long() for g in G); fail = {g: [None] * N for g in G}
    for g in G:
        s = S[g]; pf = Hy[g].get("plan_fail", {}) or {}
        for i in range(N):
            if bool(end[g][i]): continue
            if float(s["start_pose"][g][i, 2]) < 0.15: f = FAILS[0]
            elif bool(s["seated_stage"][i]): f = FAILS[6]
            elif int(s["t_hand"][i]) < 0: f = FAILS[1]
            elif i in pf: f = FAILS[2]
            elif int(s["term"][i]) == 2: f = FAILS[3]
            elif int(s["t_rel"][i]) >= 0: f = FAILS[4]
            else: f = FAILS[5]
            fail[g][i] = f
    push = {(g, o): S[g]["pushed"][o] for g in G for o in G if o != g}
    return cnt, fail, push


pc = lambda m: 100.0 * float(m.float().mean()) if m.numel() else float("nan")
L = [f"# Three gears in one episode: large → medium → small, cuRobo hybrid ({datetime.date.today().isoformat()})", "",
     f"**Status:** {STATUS}", "",
     "Demo (user request 12-04). Layout C (zig-zag on the shelf-1 floor, best in the 12-02 sequential check). Per gear: carry (CarryFix RL) → "
     "move + upright (cuRobo planner v2, with the other gears as obstacle boxes) → insertion (RL) → auto release; adopted models "
     "(planner large v1-first, medium / small v2; insertion as adopted at the run). Code: `experiments/three_gears/` "
     "(`seq3_stage.py`, `seq3_patch.py`, `plan_v2_obs.py`), runner `experiments/day_1206/stage_K.sh`.", "",
     "**Simplifications (read before using the numbers):**",
     "- **Base moves between gears:** every policy was trained with its own axle at (0, 0.62), so the 3-axle base is shifted per gear "
     "(gears on the base move with it), as in the 12-02 sequential check.",
     "- **No move back between gears:** the robot starts each gear at the carry start pose.",
     "- **Dropped gears are taken out:** a gear not seated and still in the hand or falling at the end of its turn is parked out of the scene.", "",
     "\"Pushed\" = another gear moved ≥ 30 mm or its tilt changed ≥ 30° during that gear's turn. \"On the axle\" = xy < 2 mm, root z < 0.310, "
     "tilt < 10° at the end of the episode.", ""]
rows = {}
for sd in SEEDS:
    r = load(sd)
    if r is None: L.append(f"- seed {sd}: not finished"); continue
    rows[sd] = per_env(*r)
    cnt = rows[sd][0]; json.dump({"count": cnt.tolist()}, open(f"{D}/envs_s{sd}.json", "w"))
if rows:
    C = torch.cat([rows[s][0] for s in rows]); n = len(C)
    L += [f"Seeds {', '.join(map(str, rows))} ({n} episodes).", "",
          "| gears on their axle at the end | 0 | 1 | 2 | **3** | mean |", "|---|---|---|---|---|---|",
          f"| % of episodes | {pc(C == 0):.1f} | {pc(C == 1):.1f} | {pc(C == 2):.1f} | **{pc(C == 3):.1f}** | {float(C.float().mean()):.2f} |", ""]
    if len(rows) > 1:
        L += ["| seed | 3 of 3 | mean count |", "|---|---|---|"] + [f"| {s} | {pc(rows[s][0] == 3):.1f} % | {float(rows[s][0].float().mean()):.2f} |" for s in rows] + [""]
    L += ["| gear | on its axle at the end | single-gear hybrid (5 seeds) | failure stage of the failed ones (% of episodes) |", "|---|---|---|---|"]
    for g in G:
        fl = [f for s in rows for f in rows[s][1][g]]; ok = sum(f is None for f in fl)
        ct = collections.Counter(f for f in fl if f is not None)
        L.append(f"| {g} | {100 * ok / n:.1f} % | {SINGLE[g]:.1f} % | " + ", ".join(f"{k} {100 * v / n:.1f}" for k, v in ct.most_common()) + " |")
    L += ["", "| during the turn of | pushed large | pushed medium | pushed small |", "|---|---|---|---|"]
    for g in G:
        cells = []
        for o in G:
            if o == g: cells.append("–"); continue
            m = torch.cat([rows[s][2][(g, o)] for s in rows]); cells.append(f"{pc(m):.1f} %")
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    L += ["", f"Product of the single-gear hybrid rates (independent stages): {SINGLE['large'] * SINGLE['medium'] * SINGLE['small'] / 1e4:.1f} % for 3 of 3.", ""]
    L += [f"Video env (seed 42 preferred): see `final_videos/final_1207/three_gears/`.", ""]
open(OUT, "w").write("\n".join(L) + "\n"); print(OUT)
