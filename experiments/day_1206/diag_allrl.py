"""12-03 user item 5: all-RL failures per stage, large / medium / small, 5 seeds x 256 envs (the all-RL e2e results of the final table).
Each failed episode (not seated) gets one class: the stage the episode was in when it failed (pipe_reorient fields):
  1 grasp failed       : never lifted (lift_ever: root z > 0.25 within 5 cm of the EE for >= 10 steps) and never handed off
  2 drop while carrying: lifted, never handed off, gear lost (t_loss >= 0) or drop termination
  3 stand-up failed    : handed off, gear lost during Reorient (before the switch to insertion)
  4 insertion failed   : switched to insertion (Reorient success range, or its step budget), not seated; split by how the
                         insertion got the gear (after Reorient success / after the budget, i.e. not in the success range) and
                         how it ended (dropped / time-out)
  5 time-out           : still holding the gear when the 12 s episode ended, before the insertion stage (carry not handed off,
                         or Reorient not switched)
Large Reorient reaches its success range in only ~5 % of hand-overs and the insertion seats ~55 % of the budget hand-overs, so a
budget hand-over is not by itself a stand-up failure; the gear's distance at the switch does not separate seated from failed either
(large: ~50 mm in both). Hence classes by stage + the hand-over split inside the insertion class.
Shares are % of all episodes (1280 per gear), (% of failures).
usage: python diag_allrl.py <out.md> [--json out.json]"""
import sys, json, torch
SRC = {"large": "experiments/hybrid_ft/e2e/rlonly", "medium": "experiments/hybrid_medium/e2e/rlonly", "small": "experiments/hybrid_small/e2e/rlonly"}
SEEDS = (42, 7, 123, 1001, 2002)
NAMES = ["집기 실패", "옮기는 중 낙하", "세우기 실패", "삽입 실패", "시간 초과"]
out, res = [], {}
for g, pre in SRC.items():
    D = [torch.load(f"{pre}_s{s}.pt", weights_only=False) for s in SEEDS]
    cat = lambda k: torch.cat([d[k] for d in D])
    se = cat("seated").bool(); lift = cat("lift_ever").bool(); H = cat("t_hand") >= 0; term = cat("term")
    lost = cat("t_loss") >= 0; lph = cat("loss_phase"); tro = cat("t_ro"); ros = cat("ro_succ").bool(); n = len(se)
    tl, th = cat("t_loss"), cat("t_hand")
    f = ~se
    c1 = f & ~lift & ~H  # (a few hand-offs happen without the strict lift flag; they count by their later stage)
    dropped = lost | (term == 2)
    c2 = f & lift & ~H & dropped
    lost_ro = H & (tro < 0) & dropped  # lost during Reorient (never switched)
    c3 = f & lost_ro
    c4 = f & H & (tro >= 0)
    c4_ok, c4_bud = c4 & ros, c4 & ~ros; c4_drop = c4 & dropped; c4_time = c4 & ~dropped
    c5 = f & ((lift & ~H & ~dropped) | (H & (tro < 0) & ~dropped))
    C = [c1, c2, c3, c4, c5]; assert int((c1.int() + c2.int() + c3.int() + c4.int() + c5.int()).max()) <= 1, g; assert int(sum(int(c.sum()) for c in C)) == int(f.sum()), g
    p = lambda m: 100.0 * float(m.sum()) / n
    res[g] = dict(n=n, seated=p(se), classes={k: p(c) for k, c in zip(NAMES, C)}, of_fail={k: 100.0 * float(c.sum()) / max(int(f.sum()), 1) for k, c in zip(NAMES, C)},
                  insert=dict(after_ro_success=p(c4_ok), after_budget=p(c4_bud), dropped=p(c4_drop), timeout=p(c4_time)),
                  ins_rate_ok=100.0 * float((se & H & (tro >= 0) & ros).sum()) / max(int((H & (tro >= 0) & ros).sum()), 1),
                  ins_rate_bud=100.0 * float((se & H & (tro >= 0) & ~ros).sum()) / max(int((H & (tro >= 0) & ~ros).sum()), 1),
                  ins_given_ro=100.0 * float((se & H & ros).sum()) / max(int((H & ros).sum()), 1), ro_given_H=100.0 * float((H & ros).sum()) / max(int(H.sum()), 1),
                  H=p(H), lifted=p(lift), per_seed=[round(100.0 * float(d["seated"].float().mean()), 1) for d in D])
L = ["### 전체 RL 실패 단계별 분류 (5 seeds × 256 envs = 1280 episodes per gear; % of all episodes, (% of failures))", "",
     "| gear | seated | " + " | ".join(NAMES) + " | 가장 큰 단계 |", "|---|---|" + "---|" * len(NAMES) + "---|"]
for g, r in res.items():
    big = max(r["classes"], key=r["classes"].get)
    L.append(f"| {g} | {r['seated']:.1f} % | " + " | ".join(f"{r['classes'][k]:.1f} % ({r['of_fail'][k]:.0f} %)" for k in NAMES) + f" | **{big}** |")
L += ["", "| gear | lifted | handed off | Reorient success of handed off | seated: after Reorient success / after budget hand-over | 삽입 실패 split: after Reorient success / after budget | 삽입 실패 split: dropped / time-out |",
      "|---|---|---|---|---|---|---|"]
for g, r in res.items():
    i = r["insert"]
    L.append(f"| {g} | {r['lifted']:.1f} % | {r['H']:.1f} % | {r['ro_given_H']:.1f} % | {r['ins_rate_ok']:.1f} % / {r['ins_rate_bud']:.1f} % | "
             f"{i['after_ro_success']:.1f} / {i['after_budget']:.1f} % | {i['dropped']:.1f} / {i['timeout']:.1f} % |")
L += ["", "Sources: " + ", ".join(f"{g} `{p}_s*.pt`" for g, p in SRC.items()) + ". Classes in pipeline order, one per failed episode (see diag_allrl.py)."]
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print("\n".join(L))
if "--json" in sys.argv: json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
