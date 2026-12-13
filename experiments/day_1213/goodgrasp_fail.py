"""12-13 (user: "1번 일단 해줘"): why do insertions fail when the gear was grasped straight (in-hand < 15 deg at the carry hand-off)?
Reads the adopted 5-seed e2e results (day_1211 state), no sim. Insertion phase starts at the end of the cuRobo segment (hybrid, t_seg)
or at the Reorient switch (all-RL, t_ro). Shelf monitor events (geometric, within ~3 mm) give gripper / gear contacts with the
3-axle base (peg_base) during that phase. End state of the gear (last alive step): xy from the axle, tilt, z."""
import os, torch, numpy as np
os.chdir(os.path.expanduser("~/shelf_retrieval")); S = (42, 7, 123, 1001, 2002)
def pref(line): return line.split()[0]
CH = {}
for g in ("large", "medium", "small"):
    CH[(g, "hybrid")] = pref(open(f"experiments/day_1211/adopted_{g}.txt").read())
    CH[(g, "all-RL")] = pref(open(f"experiments/day_1211/adopted_allrl_{g}.txt").read())
L = ["# Straight grasps that still fail the insertion (2026-12-13)", "",
     "Adopted chains of `experiments/day_1211` (5 seeds × 256 envs each), no new simulation. **Good grasp** = in-hand angle < 15° at the carry "
     "hand-off and the gear reached the insertion phase (hybrid: end of the cuRobo move; all-RL: Reorient switch). Contacts are the shelf "
     "monitor's geometric ones (within ~3 mm of the 3-axle base box, `peg_base`), counted only during the insertion phase. End state = last "
     "alive step: on the axle = xy < 3 mm.", ""]
rows = []; detail = []
for (g, m), P in CH.items():
    n_g = n_s = 0; c = dict(false_ho=0, transfer=0, ins_slip=0, released=0, held_end=0, drop=0); te = []; ends = []
    for s in S:
        f = f"{P}_s{s}.pt"
        if not os.path.exists(f): continue
        d = torch.load(f, weights_only=False); h = torch.load(f"{P}_s{s}_hyb.pt", weights_only=False)
        t0 = h["t_seg"] if m == "hybrid" else d["t_ro"]; ih = d["hand"][:, 3]
        good = (d["t_hand"] >= 0) & (ih < 15) & (t0 >= 0); seat = d["seated"].bool(); tl_ = d["t_loss"]; tr = d["t_rel"]
        for i in torch.nonzero(good).flatten().tolist():
            n_g += 1
            if seat[i]: n_s += 1; continue
            z, xy, tl, _ = d["end"][i].tolist()
            if not bool(d["lift_ever"][i]): c["false_ho"] += 1  # hand-off triggered but the gear was never lifted (z stays at rest)
            elif m == "hybrid" and not bool(d["bheld"][i]): c["transfer"] += 1
            elif int(d["term"][i]) == 2 and tl_[i] < 0: c["drop"] += 1
            elif tl_[i] >= 0 and tl_[i] < t0[i] and tr[i] < 0: c["transfer"] += 1
            elif tl_[i] >= 0 and tr[i] < 0: c["ins_slip"] += 1; te.append(int(tl_[i] - t0[i]))
            elif tr[i] >= 0: c["released"] += 1; ends.append(("rel", xy, tl, z))
            else: c["held_end"] += 1; ends.append(("held", xy, tl, z))
    nf = n_g - n_s; pc = lambda a, b: f"{100 * a / max(b, 1):.0f} %"
    rows.append(f"| {g} | {m} | {n_g} | {pc(n_s, n_g)} | {nf} ({pc(nf, n_g)}) | {c['false_ho']} | {c['transfer']} | {c['ins_slip']} | {c['released']} | {c['held_end']} | {c['drop']} |")
    q = lambda x: np.round(np.percentile(x, [10, 50, 90]), 1).tolist() if x else []
    for k in ("rel", "held"):
        E = [e for e in ends if e[0] == k]
        if E: detail.append(f"- {g} {m}, {'released' if k == 'rel' else 'still held at the end'} ({len(E)}): xy from the axle {q([e[1] for e in E])} mm, tilt {q([e[2] for e in E])} deg, z {q([e[3] for e in E])} m")
    if te: detail.append(f"- {g} {m}, slipped in the insertion phase ({len(te)}): steps after the insertion start {q(te)}")
L += ["| gear | chain | good grasps | seated | failed | gear never lifted (false hand-off) | lost from the hand before the insertion (transfer) | lost in the insertion phase | released by the auto rule, not seated | still held at the end (time-out) | drop termination |",
      "|---|---|---|---|---|---|---|---|---|---|---|"] + rows + ["", "Details (p10 / p50 / p90):", ""] + detail + ["",
      "Note: the shelf monitor's gripper-to-base contact (within 3 mm) is 100 % in seated episodes too, so it is not used as a failure cause."]
open("experiments/2026-12-13_goodgrasp_failures.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[6:]))
