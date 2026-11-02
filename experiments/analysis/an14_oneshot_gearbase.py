"""One-shot classification for GearBase episodes (play_log PLOG dumps, one env).

an13_oneshot.py does not fit GearBase:
  - its knock check fires on every episode: the gear's root is ~2 cm off its centre, so when the gear spins on
    the axle the root moves several cm while the hand is away;
  - counting closes does not work either: in every episode the fingers half-close on the gear at step 6-9 while
    the hand is still settling, and the policy then fumbles (pinch, reopen, re-pinch) for a long time.
Here:
  success  = the gear is lifted (> 0.245) and stays lifted from the first lift to the end of the episode (time-out)
  one-shot = success where the gear is pulled off in the first approach: first lift within EARLY steps, with no
             reopening (finger < 0.25) after the gear left its rest height (> 0.205)
Usage: python an14_oneshot_gearbase.py <state.pt>...
"""
import sys

import torch

LIFT, NEAR, CLOSED, OPEN, SKIP = 0.245, 0.07, 0.35, 0.25, 2
EARLY, UP = 80, 0.205  # steps (1.6 s); gear left the axle rest


def episode(path):
    D = torch.load(path)
    X = D["data"].float()
    C = {k: i for i, k in enumerate(D["cols"])}
    r = (X[SKIP:, C["reset"]] > 0).nonzero()
    return (X[: int(r[0]) + SKIP] if len(r) else X), C


def classify(S, C):
    gz, fj, dist = S[:, C["gz"]], S[:, C["fj"]], S[:, C["dist"]]
    closes, state = [], 0
    for t in range(SKIP, len(S)):
        if state == 0 and fj[t] > CLOSED and dist[t] < NEAR:
            closes.append(t)
            state = 1
        elif state == 1 and fj[t] < OPEN:
            state = 0
    lifted = gz > LIFT
    if not lifted.any():
        return "not lifted", closes, -1
    tl = int(lifted.nonzero()[0])
    if not lifted[tl:].all() or len(S) < 247:
        return "lifted, then dropped / set down", closes, tl
    rest = (gz[:tl] <= UP).nonzero()
    tu = int(rest[-1]) + 1 if len(rest) else 0  # start of the pull that lifted it
    clean = tl < EARLY and not (fj[tu:] < OPEN).any()
    return ("one-shot" if clean else "success (fumbled first)"), closes, tl


if __name__ == "__main__":
    from collections import Counter

    res = []
    for p in sys.argv[1:]:
        S, C = episode(p)
        why, closes, tl = classify(S, C)
        res.append(why)
        print(f"{p}: {why} | closes at {closes} | first lift {tl}")
    n = len(res)
    print(f"episodes {n}")
    for k, c in Counter(res).most_common():
        print(f"   {k:32s} {c:3d}  {100 * c / n:5.1f}%")
