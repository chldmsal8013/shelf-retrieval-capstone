"""12-04 user request: additions to the 12-06 final table, applied on top of what make_final_1206(b).py writes.
Idempotent (old additions are stripped by their markers and rebuilt), writes only if the text changed, so it can be rerun any time
(after_queue3.sh reruns it while the queue may regenerate the table). The table body (rule 10 deg / 0.326) is not changed.
  1. confirmation-seed note for D5 (all-RL large model_5700 -> model_8000), seeds 1001 / 2002 only;
  2. section under the table: release sweep (G, large, models model_5700 / model_9200) and, when run, the adopted-model table at
     20 deg / 0.326 (stage_G2.sh, experiments/day_1206/G2).
usage: python final_extra.py [<final table md>]"""
import os, sys, torch
os.chdir(os.path.expanduser("~/shelf_retrieval")); Q = "experiments/day_1206"
F = sys.argv[1] if len(sys.argv) > 1 else "experiments/2026-12-06_final_comparison.md"
MK = "<!-- extra-1204 -->"; S0, S1 = "<!-- extra-1204 sweep start -->", "<!-- extra-1204 sweep end -->"
SEEDS = (42, 7, 123, 1001, 2002)


def mean(pre, seeds=SEEDS):
    fs = [f"{pre}_s{s}.pt" for s in seeds]
    if not all(os.path.exists(f) for f in fs): return None
    return sum(100 * float(torch.load(f, weights_only=False)["seated"].float().mean()) for f in fs) / len(fs)


f1 = lambda v: "–" if v is None else f"{v:.1f} %"
d1 = lambda a, b: "–" if a is None or b is None else f"{a - b:+.1f}"
if not os.path.exists(F): sys.exit(f"missing {F}")
T = open(F).read()
if "## Models" not in T or "Definitions as the 12-03 table" not in T: sys.exit("table incomplete, not changed")
# strip previous additions
if S0 in T: T = T[:T.index(S0)] + T[T.index(S1) + len(S1) + 2:]
T = "\n".join(l for l in T.split("\n") if MK not in l)

# 1. D5 confirmation-seed note (after the small E note)
a, b = mean("experiments/day_1206/D5/e2e/ft8000", (1001, 2002)), mean("experiments/hybrid_ft/e2e/rlonly", (1001, 2002))
if a is not None and b is not None:
    verdict = "확인용 시드에서도 상승" if a - b >= 0.5 else ("확인용 시드에서는 하락" if a - b <= -0.5 else "변화 없음")
    note = (f"- 전체 RL large (model_5700 → D5 model_8000): 확인용 시드 {b:.1f} → {a:.1f} %, **{verdict}** ({a - b:+.1f}; "
            f"5-seed 45.0 → 46.7 %). {MK}")
    L = T.split("\n"); k = next((i for i, l in enumerate(L) if l.startswith("- small (model_12350")), None)
    if k is not None: L.insert(k + 1, note)
    T = "\n".join(L)

# 2. release sweep section, right under the table (before "## Models")
G = f"{Q}/G"; BASE = {"allrl": "experiments/hybrid_ft/e2e/rlonly", "hyb": "experiments/hybrid_v2/e2e/v1f"}
CONDS = [(10, "0.326"), (15, "0.326"), (20, "0.326"), (10, "0.318"), (15, "0.318"), (20, "0.318")]
rows, gaps = [], []
for t, z in CONDS:
    r = [mean(BASE[m]) if (t, z) == (10, "0.326") else mean(f"{G}/{m}/t{t}_z{z}") for m in ("allrl", "hyb")]
    if r[0] is not None and r[1] is not None: gaps.append(r[1] - r[0])
    rows.append(f"| {t}° / {z}{' (기준 규칙)' if (t, z) == (10, '0.326') else ''} | {f1(r[0])} | {f1(r[1])} | {d1(r[1], None if r[0] is None else r[0])} |")
gp = f" (하이브리드 − 전체 RL: {min(gaps):+.1f} ~ {max(gaps):+.1f} %p, {len(gaps)} 조건)" if gaps else ""
X = [S0, "## 놓기 규칙 스윕 (G, 평가만)", "",
     f"**최종 표의 기준 규칙은 기존 10° / 0.326 그대로 유지.** 규칙 완화 시 두 방식 모두 상승, 차이는 유지{gp}.", "",
     "자동 놓기: 축에서 4 mm 이내, root z ∈ [하한, 0.340], 기울기 < 한계. 하한 0.326 / 0.318 × 기울기 한계 10 / 15 / 20°만 바꾸고 나머지는 그대로. "
     "Large만, 모델은 스윕 당시 기준인 전체 RL model_5700 (D5 이전) / 하이브리드 model_9200 (E_large 이전, v1-first) — 위 표의 채택 모델과 다르므로 "
     "위 표의 숫자와 직접 비교하지 않음. 256 envs × seeds 42 / 7 / 123 / 1001 / 2002. 상세 (놓은 뒤 실패 유형 등): `experiments/*_release_sweep.md`.", "",
     "| 기울기 한계 / z 하한 | 전체 RL (model_5700) | 하이브리드 (model_9200) | 차이 (%p) |", "|---|---|---|---|"] + rows + [""]
# adopted models at 20 / 0.326 (stage_G2.sh)
G2 = f"{Q}/G2"; X += ["### 채택 모델 기준 (20° / 0.326)", ""]
if os.path.exists(f"{G2}/models.txt"):
    X += ["10° / 0.326 = 위 최종 표의 값 (같은 모델). 위 표 본문은 바뀌지 않음.", "",
          "| gear | method | model | 10° / 0.326 (최종 표) | **20° / 0.326** | Δ |", "|---|---|---|---|---|---|"]
    diffs = {}
    for line in open(f"{G2}/models.txt"):
        g, m, ck, base = line.split()[:4]
        r0, r1 = mean(base), mean(f"{G2}/{g}_{m}_t20")
        lab = "전체 RL" if m == "allrl" else "하이브리드"
        n = sum(os.path.exists(f"{G2}/{g}_{m}_t20_s{s}.pt") for s in SEEDS)
        c1 = f"**{r1:.1f} %**" if r1 is not None else f"진행 중 ({n} / 5 seeds)"
        X.append(f"| {g} | {lab} | `{os.path.basename(os.path.dirname(ck))}/{os.path.basename(ck)}` | {f1(r0)} | {c1} | {d1(r1, r0)} |")
        diffs.setdefault(g, {})[m] = (r0, r1)
    gl = [f"{g} {v['hyb'][0] - v['allrl'][0]:+.1f} → {v['hyb'][1] - v['allrl'][1]:+.1f}" for g, v in diffs.items()
          if all(x is not None for p in ("allrl", "hyb") if p in v for x in v[p]) and len(v) == 2]
    if gl: X += ["", "하이브리드 − 전체 RL (%p), 10° → 20°: " + ", ".join(gl) + "."]
    if os.path.exists(f"{G2}/status.txt"): X += ["", f"**상태:** {open(f'{G2}/status.txt').read().strip()}"]
else:
    X += ["아직 실행 안 함: GPU가 비는 때 (K 이후) 마감 전에 끝날 수 있을 때만 실행 (`experiments/day_1206/stage_G2.sh`). "
          "시간이 없으면 \"진행 중\"으로 남음."]
X += ["", S1]
k = T.index("## Models"); T2 = T[:k] + "\n".join(X) + "\n\n" + T[k:]
if T2 != open(F).read(): open(F, "w").write(T2); print("updated", F)
else: print("unchanged", F)
