"""12-05 three-gear demo report, new counting rule (user decision 12-05). seq3_report.py is left as it was.
A gear counts as seated only if it is on its axle at the end of its OWN turn and still on its axle at the end of the episode
(the old rule counted the episode end only, so a gear still held above its axle when its turn timed out and dropped onto the axle
when the next turn reset the robot counted as seated). The old-rule values are kept at the bottom ("이전 기준(과대 집계)").
usage: python seq3_report2.py --out <md> --run "<label>::<dir>::<order a,b,c>::<seeds a,b>::<status>" [--run ...] [--note <line>] ...
Per run reads <dir>/<gear>_s<seed>.state.pt (seq3_stage.py) and <dir>/<gear>_s<seed>_hyb.pt (cuRobo plan failures)."""
import os, argparse, datetime, collections, torch
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", action="append", default=[])
ap.add_argument("--note", action="append", default=[]); A = ap.parse_args()
SINGLE = {"large": 57.3, "medium": 58.3, "small": 31.7}  # adopted single-gear hybrid, 5 seeds (12-04)
FAILS = ["앞 차례에서 선반 밖으로 밀림", "집기 (들어 올리지 못함)", "cuRobo 계획 실패", "떨어뜨림", "놓은 뒤 실패", "삽입 시간 초과",
         "자기 차례 안에서 꽂혔다가 빠짐", "꽂은 뒤 다른 기어 차례에 밀려 빠짐"]
pc = lambda m: 100.0 * float(m.float().mean()) if m.numel() else float("nan")


def load(D, order, seed):
    st = {g: f"{D}/{g}_s{seed}.state.pt" for g in order}
    if not all(os.path.exists(f) for f in st.values()): return None
    S = {g: torch.load(st[g], weights_only=False) for g in order}
    Hy = {g: torch.load(f"{D}/{g}_s{seed}_hyb.pt", weights_only=False) if os.path.exists(f"{D}/{g}_s{seed}_hyb.pt") else {} for g in order}
    return S, Hy


def per_env(S, Hy, order):
    N = S[order[0]]["num_envs"]; end = S[order[-1]]["final_seated"]
    own = {g: S[g]["final_seated"][g] for g in order}; ok = {g: own[g] & end[g] for g in order}
    cnt = sum(ok[g].long() for g in order); old = sum(end[g].long() for g in order)
    fail = {g: [None] * N for g in order}
    for g in order:
        s = S[g]; pf = Hy[g].get("plan_fail", {}) or {}
        for i in range(N):
            if bool(ok[g][i]): continue
            if float(s["start_pose"][g][i, 2]) < 0.15: f = FAILS[0]
            elif bool(own[g][i]): f = FAILS[7]
            elif bool(s["seated_stage"][i]): f = FAILS[6]
            elif int(s["t_hand"][i]) < 0: f = FAILS[1]
            elif i in pf: f = FAILS[2]
            elif int(s["term"][i]) == 2: f = FAILS[3]
            elif int(s["t_rel"][i]) >= 0: f = FAILS[4]
            else: f = FAILS[5]
            fail[g][i] = f
    push = {(g, o): S[g]["pushed"][o] for g in order for o in order if o != g}
    late = {g: (~own[g] & end[g]) for g in order}
    return dict(cnt=cnt, old=old, ok=ok, end=end, fail=fail, push=push, late=late)


runs = []
for r in A.run:
    lab, D, order, seeds, status = r.split("::"); order = order.split(","); seeds = [int(x) for x in seeds.split(",") if x]
    R = {}
    for sd in seeds:
        x = load(D, order, sd)
        if x is not None: R[sd] = per_env(*x, order)
    runs.append(dict(lab=lab, D=D, order=order, seeds=seeds, status=status, R=R))

L = [f"# Three gears in one episode, cuRobo hybrid ({datetime.date.today().isoformat()})", "",
     "Demo (user request 12-04). Layout C (zig-zag on the shelf-1 floor). Per gear: carry (CarryFix RL) → move + upright (cuRobo "
     "planner, the other gears as obstacle boxes) → insertion (RL) → auto release; adopted models (planner large v1-first, medium / small "
     "v2). Code: `experiments/three_gears/` (`seq3_stage.py`, `seq3_patch.py`, `plan_v2_obs.py`, order option `seq3_lib.sh`), report "
     "`seq3_report2.py`.", "",
     "**Counting rule (12-05):** a gear counts as seated only if it is on its axle (xy < 2 mm, root z < 0.310, tilt < 10°) at the end of "
     "its own turn **and** still on its axle at the end of the episode. The first report also counted gears that were still held above "
     "the axle when their turn timed out and dropped onto it when the next turn reset the robot; those values are at the bottom.", "",
     "**Simplifications (read before using the numbers):**",
     "- **Base moves between gears:** every policy was trained with its own axle at (0, 0.62), so the 3-axle base is shifted per gear "
     "(gears on the base move with it).",
     "- **No move back between gears:** the robot starts each gear at the carry start pose.",
     "- **Dropped gears are taken out:** a gear not seated, not on the base and still in the hand or falling at the end of its turn is "
     "parked out of the scene.", "",
     "\"Pushed\" = another gear moved ≥ 30 mm or its tilt changed ≥ 30° during that turn.", ""]
L += [f"- {n}" for n in A.note] + ([""] if A.note else [])
summ = []
for run in runs:
    R, order = run["R"], run["order"]; ol = " → ".join(order)
    L += [f"## Order {ol} ({run['lab']})", "", f"**Status:** {run['status']}", ""]
    if not R: L += ["No finished seed.", ""]; summ.append((run, None)); continue
    C = torch.cat([R[s]["cnt"] for s in R]); n = len(C)
    L += [f"Seeds {', '.join(map(str, R))} ({n} episodes).", "",
          "| gears seated (new rule) | 0 | 1 | 2 | **3** | mean count |", "|---|---|---|---|---|---|",
          f"| % of episodes | {pc(C == 0):.1f} | {pc(C == 1):.1f} | {pc(C == 2):.1f} | **{pc(C == 3):.1f}** | {float(C.float().mean()):.2f} |", ""]
    if len(R) > 1:
        L += ["| seed | 3 of 3 | mean count |", "|---|---|---|"] + [f"| {s} | {pc(R[s]['cnt'] == 3):.1f} % | {float(R[s]['cnt'].float().mean()):.2f} |" for s in R] + [""]
    L += ["| turn | gear | seated (new rule) | single-gear hybrid (5 seeds) | failure stage of the failed ones (% of episodes) |", "|---|---|---|---|---|"]
    per = {}
    for k, g in enumerate(order):
        fl = [f for s in R for f in R[s]["fail"][g]]; ok = sum(f is None for f in fl); per[g] = 100 * ok / n
        ct = collections.Counter(f for f in fl if f is not None)
        L.append(f"| {k + 1} | {g} | {per[g]:.1f} % | {SINGLE[g]:.1f} % | " + ", ".join(f"{a} {100 * b / n:.1f}" for a, b in ct.most_common()) + " |")
    L += ["", "| during the turn of | " + " | ".join(f"pushed {o}" for o in order) + " |", "|---|" + "---|" * len(order)]
    pm = {}
    for g in order:
        cells = []
        for o in order:
            if o == g: cells.append("–"); continue
            v = pc(torch.cat([R[s]["push"][(g, o)] for s in R])); pm[(g, o)] = v; cells.append(f"{v:.1f} %")
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    L.append("")
    summ.append((run, dict(C=C, per=per, pm=pm, n=n)))
# side-by-side comparison of the orders
done = [(r, s) for r, s in summ if s is not None]
if len(done) > 1:
    L += ["## Orders side by side (new rule)", ""]
    hdr = [" → ".join(r["order"]) + f" (seeds {', '.join(map(str, r['R']))})" for r, _ in done]
    L += ["| | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(done)]
    L.append("| **mean count** | " + " | ".join(f"**{float(s['C'].float().mean()):.2f}**" for _, s in done) + " |")
    for k in range(4): L.append(f"| {k} of 3 | " + " | ".join(f"{pc(s['C'] == k):.1f} %" for _, s in done) + " |")
    for g in ("large", "medium", "small"): L.append(f"| {g} seated | " + " | ".join(f"{s['per'][g]:.1f} %" for _, s in done) + " |")
    for g, o in (("large", "medium"), ("medium", "large"), ("large", "small"), ("medium", "small"), ("small", "large"), ("small", "medium")):
        L.append(f"| {g}'s turn pushed {o} | " + " | ".join(f"{s['pm'][(g, o)]:.1f} %" for _, s in done) + " |")
    L.append("")
L += [f"Product of the single-gear hybrid rates (independent stages): {SINGLE['large'] * SINGLE['medium'] * SINGLE['small'] / 1e4:.1f} % for 3 of 3.", "",
      "Videos: `final_videos/final_1207/three_gears/`.", ""]
# old rule, kept for reference
L += ["## 이전 기준(과대 집계)", "", "Episode end only (the rule of the first report): a gear on its axle at the end of the episode counts, even if it "
      "was not seated at the end of its own turn.", ""]
for r, s in done:
    R, order = r["R"], r["order"]; O = torch.cat([R[x]["old"] for x in R])
    late = {g: int(sum(int(R[x]["late"][g].sum()) for x in R)) for g in order}
    L += [f"**{' → '.join(order)}** (seeds {', '.join(map(str, R))}): 0 / 1 / 2 / 3 of 3 = " + " / ".join(f"{pc(O == k):.1f}" for k in range(4))
          + f" %, mean {float(O.float().mean()):.2f}; per gear " + ", ".join(f"{g} {pc(torch.cat([R[x]['end'][g] for x in R])):.1f} %" for g in order)
          + "; counted only by the old rule (not seated at its own turn end): " + ", ".join(f"{g} {late[g]}" for g in order) + " episodes.", ""]
open(A.out, "w").write("\n".join(L) + "\n"); print(A.out)
