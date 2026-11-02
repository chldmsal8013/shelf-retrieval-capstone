"""GearBase failure breakdown from an eval_gaplog GLOG dump (many envs).

Per complete episode:
  success      the lifting reward fired >= 10 consecutive steps (= eval "sustained")
  lifted_fail  gear went above 0.245 but no 10-step run: why (late lift / dropped back / grasp check off while up)
  partial      gear rose off its rest (> 0.205) but never reached 0.245: started up the axle and stopped
  stuck        gear never left its rest, but the hand came to it (fingers closed near the gear)
  no_contact   gear never left its rest and the fingers never closed near it
Also: EE height at closes, time to first lift, the pull direction while the gear climbs the axle.
Usage: python an15_gearbase_gap.py gaplog.pt
"""
import sys
from collections import Counter, defaultdict

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from an13_oneshot import episodes, runs  # noqa: E402

LIFT, REST, NEAR, CLOSED = 0.245, 0.205, 0.07, 0.35
OFF = 0.0203  # gear mesh origin -> centre, along the gear's own x (pose has no tilt at rest)


def main(p):
    D = torch.load(p)
    X = D["data"].float()
    C = {k: i for i, k in enumerate(D["cols"])}
    eps = episodes(X, C)
    cat = Counter()
    why = Counter()
    info = defaultdict(list)
    for S in eps:
        g = lambda k: S[:, C[k]]
        L = len(S)
        gz, fj, dist, ez, rew = g("gz"), g("fj"), g("dist"), g("ez"), g("rew") > 0
        cx = g("gx") + OFF * torch.cos(g("gyaw"))
        cy = g("gy") + OFF * torch.sin(g("gyaw"))
        dxy = torch.hypot(g("ex") - cx, g("ey") - cy)
        closed = (fj > CLOSED) & (dist < NEAR)
        closed[:2] = False
        best = max([l for _, l in runs(rew)] or [0])
        lifted = gz > LIFT
        tc = closed.nonzero().flatten()
        if len(tc):
            info["ez_at_close"].append(float(ez[tc].median()))
            info["dxy_at_close"].append(float(dxy[tc].median()))
        if best >= 10:
            c = "success"
            info["t_lift_success"].append(int(lifted.nonzero()[0]))
        elif lifted.any():
            c = "lifted_fail"
            tl = int(lifted.nonzero()[0])
            info["t_lift_fail"].append(tl)
            if L - tl < 15:
                why["lifted in the last 15 steps (no time for 10)"] += 1
            elif not lifted[tl:].all() and (gz[tl:] < 0.235).any():
                # gear came back down: was the hand still up (slip) or did it come down with the gear (set down)?
                t2 = tl + int((gz[tl:] < 0.235).nonzero()[0])
                if ez[t2] > gz[t2] + 0.08:
                    why["slipped out of the hand (EE stayed up)"] += 1
                else:
                    why["came back down with the hand"] += 1
            elif L < 247:
                why["episode terminated (drop/blow-up) while up"] += 1
            else:
                why["stayed up but grasp check off (no 10-step run)"] += 1
            info["fail_max_gz"].append(float(gz.max()))
        elif (gz > REST).any():
            c = "partial"
            info["partial_max_gz"].append(float(gz.max()))
        elif closed.any():
            c = "stuck"
        else:
            c = "no_contact"
        cat[c] += 1
        # pull direction while the gear climbs the axle (rest -> 0.225) with the hand near it
        climb = (gz > 0.203) & (gz < 0.225) & (dist < 0.08)
        idx = climb.nonzero().flatten()
        idx = idx[(idx > 0)]
        if len(idx):
            dv = S[idx, :][:, [C["ex"], C["ey"], C["ez"]]] - S[idx - 1, :][:, [C["ex"], C["ey"], C["ez"]]]
            h, v = torch.norm(dv[:, :2], dim=1).sum(), dv[:, 2].sum()
            info[f"pull_h/v_{'lifted' if lifted.any() else 'not_lifted'}"].append(float(h / max(abs(float(v)), 1e-4)))
            info[f"pull_dz_{'lifted' if lifted.any() else 'not_lifted'}"].append(float(v))
    n = len(eps)
    print(f"episodes {n}")
    for k in ("success", "lifted_fail", "partial", "stuck", "no_contact"):
        print(f"  {k:12s} {cat[k]:4d}  {100 * cat[k] / n:5.1f}%")
    print("lifted_fail breakdown:")
    for k, c in why.most_common():
        print(f"  {k:48s} {c:4d}  {100 * c / n:5.1f}% of all")
    q = lambda v: (f"n {len(v)} q10/q50/q90 {torch.tensor(v, dtype=torch.float).quantile(.1):.3f}/{torch.tensor(v, dtype=torch.float).median():.3f}/"
                   f"{torch.tensor(v, dtype=torch.float).quantile(.9):.3f}") if v else "n 0"
    for k in sorted(info):
        print(f"  {k:26s} {q(info[k])}")


if __name__ == "__main__":
    main(sys.argv[1])
