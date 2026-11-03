"""GearBase precision metrics from eval_gaplog GLOG dumps (one line per file).

  lifted / sus10      episode rates (gear > 0.245 / lifting reward >= 10 consecutive steps)
  centring            per grasp attempt (fingers close on the gear on the axle), EE xy distance from TARGET at the
                      attempt's lowest EE point: median, share < 1 cm, share < 2 cm
  check / paid        share of steps where the plain grasp check passes / where grasp_hold pays (check & gear > 0.205);
                      fake grip = check high while paid stays ~0
Usage: python an16_precision_monitor.py gaplog.pt...
"""
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from an13_oneshot import episodes, runs  # noqa: E402

TARGET = (0.7452, -0.0025)  # centre of the scripted-pull extraction window (pull_physics.py --set offsets)


def summary(p):
    D = torch.load(p)
    X = D["data"].float()
    C = {k: i for i, k in enumerate(D["cols"])}
    eps = episodes(X, C)
    lifted = sus = 0
    offs = []
    for S in eps:
        g = lambda k: S[:, C[k]]
        gz, fj, dist, ez = g("gz"), g("fj"), g("dist"), g("ez")
        lifted += int((gz > 0.245).any())
        sus += int(max([l for _, l in runs(g("rew") > 0)] or [0]) >= 10)
        st = 0
        for t in range(2, len(S)):
            if st == 0 and fj[t] > 0.35 and dist[t] < 0.07 and gz[t] < 0.203:
                st, t0 = 1, t
            elif st == 1 and (fj[t] < 0.25 or t == len(S) - 1):
                k = t0 + int(ez[t0:t + 1].argmin())
                offs.append(float(torch.hypot(g("ex")[k] - TARGET[0], g("ey")[k] - TARGET[1])))
                st = 0
    n = len(eps)
    o = torch.tensor(offs)
    chk = X[..., C["grasp"]] > 0
    paid = chk & (X[..., C["gz"]] > 0.205)
    name = p.rsplit("/", 1)[-1]
    print(f"{name:34s} eps {n:4d} | lifted {100 * lifted / n:5.1f} sus10 {100 * sus / n:5.1f} | attempts {len(o):4d} "
          f"centring med {100 * o.median():.1f} cm, <1cm {100 * (o < 0.01).float().mean():4.1f}%, "
          f"<2cm {100 * (o < 0.02).float().mean():4.1f}% | check {100 * chk.float().mean():4.1f}% "
          f"paid {100 * paid.float().mean():4.1f}%", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summary(p)
