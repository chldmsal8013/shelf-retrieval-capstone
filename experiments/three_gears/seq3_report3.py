"""12-06: all-RL vs hybrid three-gear demo, side by side (new counting rule of seq3_report2.py: seated at the end of its own turn AND still
on its axle at the episode end). seq3_report2.py is left as it was.
usage: python seq3_report3.py <all-RL dir> <all-RL seeds a,b> <status> <out.md> <summary.json>
Hybrid = experiments/day_1206/K/runs (order large -> medium -> small, 5 seeds). Failure stage per failed gear (first that applies):
pushed off the shelf earlier / seated then pushed out in a later turn / seated then lost in its own turn / not lifted (grasp) /
cuRobo plan failure (hybrid) / dropped / Reorient (upright) not reached (all-RL) / failed after the release / insertion timeout."""
import os, sys, json, datetime, collections, torch
os.chdir(os.path.expanduser("~/shelf_retrieval"))
DR, SR, STATUS, OUT, SJ = sys.argv[1], [int(x) for x in sys.argv[2].split(",") if x], sys.argv[3], sys.argv[4], sys.argv[5]
DH, SH = "experiments/day_1206/K/runs", [42, 7, 123, 1001, 2002]; ORD = ["large", "medium", "small"]
F = ["앞 차례에서 선반 밖으로 밀림", "집기 (들어 올리지 못함)", "cuRobo 계획 실패", "떨어뜨림", "세우기 (Reorient) 단계에서 못 넘어감", "놓은 뒤 실패", "삽입 시간 초과",
     "자기 차례 안에서 꽂혔다가 빠짐", "꽂은 뒤 다른 기어 차례에 밀려 빠짐"]
pc = lambda m: 100.0 * float(m.float().mean()) if m.numel() else float("nan")
def load(D, sd, allrl):
    st = {g: f"{D}/{g}_s{sd}.state.pt" for g in ORD}
    if not all(os.path.exists(f) for f in st.values()): return None
    S = {g: torch.load(st[g], weights_only=False) for g in ORD}
    X = {}
    for g in ORD:
        f = f"{D}/{g}_s{sd}_hyb.pt" if not allrl else f"{D}/{g}_s{sd}.pt"
        X[g] = torch.load(f, weights_only=False) if os.path.exists(f) else {}
    return S, X
def per_env(S, X, allrl):
    N = S[ORD[0]]["num_envs"]; end = S[ORD[-1]]["final_seated"]
    own = {g: S[g]["final_seated"][g] for g in ORD}; ok = {g: own[g] & end[g] for g in ORD}; cnt = sum(ok[g].long() for g in ORD)
    fail = {g: [None] * N for g in ORD}
    for g in ORD:
        s = S[g]; pf = (X[g].get("plan_fail", {}) or {}) if not allrl else {}
        ro = X[g].get("t_ro") if allrl else None  # step of the switch to the insertion (-1: never)
        for i in range(N):
            if bool(ok[g][i]): continue
            if float(s["start_pose"][g][i, 2]) < 0.15: f = F[0]
            elif bool(own[g][i]): f = F[8]
            elif bool(s["seated_stage"][i]): f = F[7]
            elif int(s["t_hand"][i]) < 0: f = F[1]
            elif i in pf: f = F[2]
            elif int(s["term"][i]) == 2: f = F[3]
            elif ro is not None and int(ro[i]) < 0: f = F[4]
            elif int(s["t_rel"][i]) >= 0: f = F[5]
            else: f = F[6]
            fail[g][i] = f
    push = {(g, o): S[g]["pushed"][o] for g in ORD for o in ORD if o != g}
    return dict(cnt=cnt, ok=ok, fail=fail, push=push)
def run(D, seeds, allrl):
    R = {}
    for sd in seeds:
        x = load(D, sd, allrl)
        if x is not None: R[sd] = per_env(*x, allrl)
    if not R: return None
    C = torch.cat([R[s]["cnt"] for s in R]); n = len(C)
    per, fl = {}, {}
    for g in ORD:
        l = [f for s in R for f in R[s]["fail"][g]]; per[g] = 100 * sum(f is None for f in l) / n
        fl[g] = {a: 100 * b / n for a, b in collections.Counter(f for f in l if f is not None).most_common()}
    pm = {f"{g}>{o}": pc(torch.cat([R[s]["push"][(g, o)] for s in R])) for g in ORD for o in ORD if o != g}
    return dict(seeds=list(R), n=n, mean=float(C.float().mean()), dist=[pc(C == k) for k in range(4)], per=per, fail=fl, push=pm,
                per_seed={str(s): float(R[s]["cnt"].float().mean()) for s in R}, cnt42=(R[42]["cnt"].tolist() if 42 in R else None))
A = run(DR, SR, True); Hs = run(DH, [s for s in SR if A and s in A["seeds"]] or [42], False); H5 = run(DH, SH, False)
both = [i for i, (a, b) in enumerate(zip(A["cnt42"], H5["cnt42"])) if a == 3 and b == 3] if A and A["cnt42"] and H5 and H5["cnt42"] else []
a3 = [i for i, a in enumerate(A["cnt42"]) if a == 3] if A and A["cnt42"] else []
json.dump(dict(status=STATUS, allrl=A, hybrid_same=Hs, hybrid5=H5, both3_s42=both, allrl3_s42=a3), open(SJ, "w"), indent=1)
cols = [("전체 RL", A), (f"하이브리드 (같은 시드)", Hs), ("하이브리드 (5시드)", H5)]
def sd(x): return ", ".join(map(str, x["seeds"])) if x else "–"
L = [f"# Three gears in one episode: all-RL vs cuRobo hybrid ({datetime.date.today().isoformat()})", "", f"**Status (all-RL):** {STATUS}", "",
     "All-RL demo (user request 12-06, evaluation only, no training): per gear carry (CarryFix RL) → upright (Reorient RL; large Reorient V3) → "
     "all-RL insertion (adopted at run time) → auto release. Layout C, order large → medium → small, same scene patch, simplifications and "
     "counting rule as the hybrid demo (`2026-12-05_three_gears.md`): base shifted per gear so its axle is at the trained place, no move back "
     "between gears, dropped gears taken out; a gear counts only if seated at the end of its own turn and still on its axle at the episode end. "
     "Code: `experiments/three_gears/seq3_stage_rl.py`, `seq3_lib_rl.sh`, `seq3_report3.py`; runs `experiments/day_1207/R3/`.", "",
     "| | " + " | ".join(f"{k} (seeds {sd(v)})" for k, v in cols) + " |", "|---|" + "---|" * len(cols)]
row = lambda lab, fn: L.append(f"| {lab} | " + " | ".join(fn(v) if v else "–" for _, v in cols) + " |")
row("**mean count (of 3)**", lambda v: f"**{v['mean']:.2f}**")
for k in range(4): row(f"{k} of 3", lambda v, k=k: f"{v['dist'][k]:.1f} %")
for g in ORD: row(f"{g} seated", lambda v, g=g: f"{v['per'][g]:.1f} %")
for g, o in (("large", "medium"), ("large", "small"), ("medium", "large"), ("medium", "small"), ("small", "large"), ("small", "medium")):
    row(f"{g}'s turn pushed {o}", lambda v, g=g, o=o: f"{v['push'][f'{g}>{o}']:.1f} %")
L += ["", "\"Pushed\" = another gear moved ≥ 30 mm or its tilt changed ≥ 30° during that turn.", "", "**Failure stage of the failed gears (% of episodes):**", ""]
for k, v in cols:
    if not v: continue
    L += [f"- {k}: " + "; ".join(f"**{g}** " + ", ".join(f"{a} {b:.1f}" for a, b in v["fail"][g].items()) for g in ORD)]
if A and len(A["seeds"]) > 1: L += ["", "All-RL mean count per seed: " + ", ".join(f"{s}: {m:.2f}" for s, m in A["per_seed"].items())]
L += ["", f"**seed 42, env with 3 of 3 in both:** {', '.join(map(str, both)) if both else 'none'} (all-RL 3 of 3 envs at seed 42: {', '.join(map(str, a3)) if a3 else 'none'}).", ""]
open(OUT, "w").write("\n".join(L) + "\n"); print(OUT)
