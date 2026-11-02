"""Classify episodes as "one-shot success": approach -> grasp -> lift -> hold to the end, with no failure in between.

One-shot = none of these failures:
  1. knock: the gear moves (> 3 mm in a step) differently from the EE (> 1.5 cm) while the EE is > 7 cm away
  2. re-grasp: after first closing on the gear (finger > 0.35, gear < 7 cm) the gripper opens again (< 0.25)
  3. bounce: the gear leaves the floor and lands again before the lift
  4. after the first lift (> 0.245) the gear comes down, or the grasp mask drops for > 3 steps
  5. the episode does not end by time-out
Sliding the held gear along the floor before lifting is NOT a failure (the policy does this routinely).
Works on eval_gaplog / eval_blowcheck GLOG dumps (many envs) and play_log PLOG dumps (one env).
Usage: python an13_oneshot.py <log.pt>...   [--verbose]
"""
import sys
import torch

LIFT, REST_Z, LAND_Z = 0.245, 0.215, 0.205   # lift height, "left the floor", "back on the floor" (rest ~0.195)
NEAR, MOVE, REL = 0.07, 0.003, 0.015  # gear within NEAR of the EE = in the fingers; MOVE = gear moved this step;
                                     # REL = gear motion minus EE motion this step [m]
CLOSED, OPEN = 0.35, 0.25  # finger_joint: closed on the gear / opened again
GAP, SKIP = 3, 2


def runs(m):
    out, s = [], None
    for i, v in enumerate(m.tolist() + [False]):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - s))
            s = None
    return out


def classify(S, C):
    """S: (L, F) one complete episode. Returns (one_shot, reason, info)."""
    g = lambda k: S[:, C[k]]
    L = len(S)
    gp = S[:, [C["gx"], C["gy"], C["gz"]]]
    gz, fj, dist = g("gz"), g("fj"), g("dist")
    lifted = gz > LIFT
    grasp = g("grasp") > 0
    grasp[:SKIP] = False  # the cached grasp mask on the first steps still belongs to the previous episode
    step = torch.zeros(L)
    step[1:] = torch.norm(gp[1:] - gp[:-1], dim=1)
    step[:SKIP] = 0
    info = dict(L=L, t_close=-1, t_lift=-1)
    # 1. knock: the gear moved, not together with the hand, while the hand was not around it.
    # (dist alone is not enough: the EE frame lags the gear by ~1 step, so a gear carried at 2-4 m/s reads 8-12 cm)
    ep = S[:, [C["ex"], C["ey"], C["ez"]]]
    rel = torch.zeros(L)
    rel[1:] = torch.norm((gp[1:] - gp[:-1]) - (ep[1:] - ep[:-1]), dim=1)
    rel[:SKIP] = 0
    if ((step > MOVE) & (rel > REL) & (dist > NEAR)).any():
        return False, "knocked (gear moved out of hand)", info
    closed = (fj > CLOSED) & (dist < NEAR)
    closed[:SKIP] = False
    if not closed.any() or not lifted.any():
        return False, "never grasped / lifted", info
    tc, tl = int(closed.nonzero()[0]), int(lifted.nonzero()[0])
    info.update(t_close=tc, t_lift=tl)
    # 2. re-grasp: the gripper opened again after closing on the gear
    if (fj[tc:] < OPEN).any():
        return False, "re-grasp (gripper reopened)", info
    # 3. bounce: the gear left the floor and landed again before the lift
    up = (gz[:tl] > REST_Z).nonzero()
    if len(up) and (gz[int(up[0]):tl] < LAND_Z).any():
        return False, "bounced / landed before lift", info
    # 4. once lifted, stays lifted and held to the end
    if not lifted[tl:].all():
        return False, "set down / dropped after lift", info
    tg = grasp.nonzero()
    if len(tg) == 0 or any(l > GAP for _, l in runs(~grasp[int(tg[0]):])):
        return False, "grasp lost while held", info
    if L < 247:  # time-outs are logged as 248-250 steps
        return False, "episode ended early", info
    return True, "one-shot", info


def episodes(X, C):
    """complete episodes (seen from reset to reset) per env"""
    T, N, _ = X.shape
    out = []
    for e in range(N):
        r = (X[:, e, C["reset"]] > 0).nonzero().flatten().tolist()
        b = [0] + r + [T]
        for a, z in zip(b[:-1], b[1:]):
            if z <= a or z >= T:
                continue
            if a == 0 and X[0, e, C["ep_len"]] > 3:
                continue
            out.append(X[a:z, e])
    return out


if __name__ == "__main__":
    from collections import Counter

    for p in [a for a in sys.argv[1:] if not a.startswith("--")]:
        D = torch.load(p)
        X = D["data"].float()
        C = {k: i for i, k in enumerate(D["cols"])}
        if X.dim() == 2:  # play_log: one env from its first reset, (T, F) -> the first episode only
            r = (X[SKIP:, C["reset"]] > 0).nonzero()
            eps = [X[: int(r[0]) + SKIP] if len(r) else X]
        else:
            eps = episodes(X, C)
        res = [classify(S, C) for S in eps]
        n = len(res)
        k = sum(r[0] for r in res)
        print(f"{p.split('/')[-1]}: episodes {n} | one-shot {k} = {100 * k / n:.1f}%")
        for reason, c in Counter(r[1] for r in res).most_common():
            print(f"   {reason:32s} {c:4d}  {100 * c / n:5.1f}%")
        if "--verbose" in sys.argv:
            for r in res:
                print("  ", r[1], r[2])
