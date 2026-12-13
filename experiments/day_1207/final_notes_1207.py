"""Append the 12-07 queue stage results to experiments/2026-12-07_final_comparison.md (after make_final_1207.py). usage: python final_notes_1207.py <data_v3.json>"""
import json, sys, os
os.chdir(os.path.expanduser("~/shelf_retrieval")); d = json.load(open(sys.argv[1])); f1 = lambda x: "–" if x is None else f"{x:.1f}"
L = ["", "## 12-07 queue stages (user request 12-06)", "",
     "| stage | gear / method | status | 5-seed mean before → best | 확인용 시드 (1001 / 2002) before → best |", "|---|---|---|---|---|"]
for tag, st in d["stages"].items():
    L.append(f"| {tag} | {st['gear']} {'hybrid' if st['mode'] == 'hybrid' else 'all-RL'} | {st['status'] or '진행 중 / 미완료'} | {f1(st['m5_before'])} → {f1(st['m5_after'])} % | {f1(st['conf_before'])} → {f1(st['conf_after'])} % |")
L += ["", "Rule: chosen on 42 / 7 / 123, confirmed on 1001 / 2002, adopted only if the 5-seed mean is higher; a run's first checkpoint (= the start model "
      "after one update) is not a candidate (J-large: recorded as 효과 없음, 채택 안 함). Stage reports: `experiments/2026-12-07_<stage>.md`.", ""]
S = d.get("S") or {}
L += [f"**S-grasp (small carry fine-tune for a straight grasp):** {S.get('status') or '진행 중 / 미완료'}", ""]
for ch, x in (S.get("chains") or {}).items():
    L.append(f"- {ch}: carry model_{x.get('best') or '–'}; 5 seeds {f1(x['m5_before'])} → {f1(x['m5_after'])} %, 확인용 시드 {f1(x['conf_before'])} → {f1(x['conf_after'])} %, "
             f"handed off with ≥ 60° in hand {f1(x['f60_before'])} → {f1(x['f60_after'])} %" + (" (adopted)" if x.get("adopted") else ""))
L += ["", "**3개 연속 관련 작업 (전체 RL 3개 평가, 옆 기어를 피하는 집기):** 하지 않음 (사용자 결정 12-07).", ""]
r = None
if r and r.get("allrl"):
    a, h = r["allrl"], r["hybrid_same"]
    L += [f"**All-RL three-gear demo ({d.get('R3_status')}):** mean count {a['mean']:.2f} vs hybrid {h['mean']:.2f} (seeds {', '.join(map(str, a['seeds']))}); "
          f"3 of 3 {a['dist'][3]:.1f} vs {h['dist'][3]:.1f} %. Report `experiments/2026-12-07_three_gears_allrl.md`.", ""]
else: L += [f"**All-RL three-gear demo:** {d.get('R3_status') or '미실행'}.", ""]
open("experiments/2026-12-07_final_comparison.md", "a").write("\n".join(L) + "\n")
