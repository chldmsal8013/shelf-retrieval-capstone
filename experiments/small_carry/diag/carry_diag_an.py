"""Analysis of carry_diag.py output (11-26). usage: python carry_diag_an.py <diag_medium.npz> <diag_large.npz> ...
Part 1 (pre-grasp tipping): per env, first step the gear tilts > 5 deg while still on the floor (root z < 0.215, before any
physical grasp); at the step before: closest finger body, contact radius / gear radius, contact height above the root,
EE height above the gear root, EE speed (horizontal / vertical, mean of the 3 steps before), finger joint.
Part 2 (in-hand angle over the carry): events per env: grasp (start of the first physical hold >= 10 steps: root z > 0.215,
within 5 cm of the EE point), lift_done (gear root z > 0.35), exit (gear x < 0.5), turned (gear azimuth > 60 deg),
hand-off (held, xy < 3 cm of the peg). In-hand angle = angle between gear axis and gripper approach axis (0 = flat grasp).
Also the in-hand angle change and EE speed over windows."""
import sys
import numpy as np

PEG = np.array([0.0, 0.62]); DT = 0.02


def zax(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def pct(x, p=(10, 50, 90)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return np.round(np.percentile(x, p), 1).tolist() if x.size else "-"


for path in sys.argv[1:]:
    d = np.load(path); G = path.split("diag_")[-1].split(".")[0]
    g, gq, ee, eeq, fin, held, done = d["g"], d["gq"], d["ee"], d["eeq"], d["fin"], d["held"], d["done"]
    cd, cr, ch, cb, FN, RG = d["cd"], d["cr"], d["ch"], d["cb"], d["finger_names"], float(d["RG"])
    T, N = fin.shape
    alive = np.cumsum(done, 0) == 0  # first episode only (done at step t -> later steps are a new episode)
    alive = np.concatenate([np.ones((1, N), bool), alive[:-1]], 0) & ~done
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (gq[..., 1] ** 2 + gq[..., 2] ** 2), -1, 1)))
    inh = np.degrees(np.arccos(np.clip(np.abs((zax(gq) * zax(eeq)).sum(-1)), 0, 1)))
    dist = np.linalg.norm(g - ee, axis=-1)
    phys = (g[..., 2] > 0.215) & (dist < 0.05) & alive
    # first physical hold streak >= 10
    t_grasp = np.full(N, -1)
    for i in range(N):
        s = 0
        for t in range(T):
            s = s + 1 if phys[t, i] else 0
            if s >= 10: t_grasp[i] = t - 9; break
    eev = np.zeros_like(ee); eev[1:] = (ee[1:] - ee[:-1]) / DT
    print(f"\n========== {G} (N {N}, gear radius {RG * 1000:.0f} mm) ==========")
    # ---------- part 1 ----------
    t_tip = np.full(N, -1)
    for i in range(N):
        lim = t_grasp[i] if t_grasp[i] >= 0 else T
        for t in range(1, lim):
            if not alive[t, i]: break
            if tilt[t, i] > 5 and g[t, i, 2] < 0.215: t_tip[i] = t; break
    tipped = t_tip >= 0
    print(f"PART1 tipped (> 5 deg on the floor) before the first physical grasp: {tipped.mean() * 100:.1f}% at step {pct(t_tip[tipped])} | "
          f"grasped without tipping first: {((t_grasp >= 0) & ~tipped).mean() * 100:.1f}% | never grasped: {(t_grasp < 0).mean() * 100:.1f}%")
    idx = np.nonzero(tipped)[0]; tb = t_tip[idx] - 1
    body = FN[cb[tb, idx]]; gap = cd[tb, idx] * 1000; rr = cr[tb, idx] / RG; hh = ch[tb, idx] * 1000
    dz = (ee[tb, idx, 2] - g[tb, idx, 2]) * 1000
    vh = np.array([np.linalg.norm(eev[max(1, t - 2):t + 1, i, :2], axis=-1).mean() for t, i in zip(tb, idx)])
    vz = np.array([eev[max(1, t - 2):t + 1, i, 2].mean() for t, i in zip(tb, idx)])
    fo = fin[tb, idx]
    touching = gap < 2.0
    print(f"PART1 at the step before tipping: closest finger point within 2 mm of the gear: {touching.mean() * 100:.0f}%")
    u, c = np.unique(body[touching], return_counts=True); print("  touching body:", dict(zip(u.tolist(), c.tolist())))
    print(f"  contact radius / gear radius p10/50/90 {pct(rr[touching], (10, 50, 90))} (1.0 = tooth tip; >0.9 rim: {(rr[touching] > 0.9).mean() * 100:.0f}%) | "
          f"contact height above root mm {pct(hh[touching])} (gear spans 5-30; teeth 5-14.5, hub 14.5-30)")
    print(f"  EE above gear root mm {pct(dz)} | EE horizontal speed m/s {pct(vh)} | EE vertical speed m/s {pct(vz)} | finger joint {pct(fo)} (0 open, 0.8 closed)")
    # compare with grasps that did NOT tip first: same quantities at the grasp start
    ok = np.nonzero((t_grasp >= 0) & ~tipped)[0]
    if ok.size:
        tg = np.maximum(t_grasp[ok] - 1, 1)
        vh2 = np.array([np.linalg.norm(eev[max(1, t - 2):t + 1, i, :2], axis=-1).mean() for t, i in zip(tg, ok)])
        print(f"  (no-tip grasps, step before grasp n {ok.size}: EE above gear root mm {pct((ee[tg, ok, 2] - g[tg, ok, 2]) * 1000)} | EE horiz speed {pct(vh2)} | finger {pct(fin[tg, ok])})")
    # all envs, approach phase (steps 1..t_first_touch): EE speed and height when the closest finger first gets within 2 mm
    t_touch = np.array([next((t for t in range(1, T) if alive[t, i] and cd[t, i] < 0.002), -1) for i in range(N)])
    m = t_touch > 0; tt = t_touch[m]; ii = np.nonzero(m)[0]
    vh3 = np.array([np.linalg.norm(eev[max(1, t - 2):t + 1, i, :2], axis=-1).mean() for t, i in zip(tt, ii)])
    print(f"PART1 first finger touch (all envs, n {m.sum()}): step {pct(tt)} | body " + str(dict(zip(*[x.tolist() for x in np.unique(FN[cb[tt, ii]], return_counts=True)])))
          + f" | r/R {pct(cr[tt, ii] / RG)} h mm {pct(ch[tt, ii] * 1000)} | EE above root mm {pct((ee[tt, ii, 2] - g[tt, ii, 2]) * 1000)} | EE horiz speed {pct(vh3)} | finger {pct(fin[tt, ii])}"
          + f" | tipped within 10 steps after the first touch {np.mean([tilt[min(T - 1, t + 10), i] > 5 or tilt[t:t + 11, i].max() > 5 for t, i in zip(tt, ii)]) * 100:.0f}%")
    # ---------- part 2 ----------
    az = np.degrees(np.arctan2(g[..., 1], g[..., 0])); xy = np.linalg.norm(g[..., :2] - PEG, axis=-1)
    ev = {"grasp": t_grasp}
    def first(cond):
        out = np.full(N, -1)
        for i in range(N):
            if t_grasp[i] < 0: continue
            w = np.nonzero(cond[t_grasp[i]:, i] & alive[t_grasp[i]:, i])[0]
            if w.size: out[i] = t_grasp[i] + w[0]
        return out
    hp = phys | (held & alive)
    ev["lift_done"] = first(hp & (g[..., 2] > 0.35)); ev["exit"] = first(hp & (g[..., 0] < 0.5)); ev["turned"] = first(hp & (az > 60))
    ev["handoff"] = first(hp & (xy < 0.03))
    print(f"PART2 in-hand angle (gear axis vs gripper approach axis) at events (envs that reach the event): p10/50/90 deg, share <= 15 / > 30 deg")
    for k, tv in ev.items():
        m = tv >= 0
        if not m.any(): print(f"  {k:9s} n 0"); continue
        a_ = inh[tv[m], np.nonzero(m)[0]]
        print(f"  {k:9s} n {m.sum():3d} step {pct(tv[m])} | in-hand {pct(a_)} | <=15: {(a_ <= 15).mean() * 100:4.0f}%  >30: {(a_ > 30).mean() * 100:4.0f}%")
    # change per segment (same envs reach both ends)
    segs = [("grasp", "lift_done"), ("lift_done", "exit"), ("exit", "turned"), ("turned", "handoff")]
    for s0, s1 in segs:
        m = (ev[s0] >= 0) & (ev[s1] >= 0) & (ev[s1] > ev[s0])
        if not m.any(): continue
        ii = np.nonzero(m)[0]; da = inh[ev[s1][m], ii] - inh[ev[s0][m], ii]
        sp = np.array([np.linalg.norm(eev[a0:a1 + 1, i], axis=-1).max() for a0, a1, i in zip(ev[s0][m], ev[s1][m], ii)])
        print(f"  segment {s0:9s} -> {s1:9s} n {m.sum():3d} | change in-hand deg p10/50/90 {pct(da)} | |change| > 10 deg {(np.abs(da) > 10).mean() * 100:.0f}% | max EE speed m/s {pct(sp)}")
    # grasp moment: in-hand angle at the first step the gear is lifted 2 cm vs 10 steps before (closing)
    m = t_grasp >= 10; ii = np.nonzero(m)[0]
    print(f"  grasp moment: tilt of the gear (world) at grasp start {pct(tilt[t_grasp[m], ii])} | in-hand at grasp start {pct(inh[t_grasp[m], ii])} | 10 steps later {pct(inh[np.minimum(t_grasp[m] + 10, T - 1), ii])}")
    # deceleration: last 30 steps before hand-off, EE speed drop vs in-hand change
    m = ev["handoff"] >= 30; ii = np.nonzero(m)[0]
    if m.any():
        th = ev["handoff"][m]
        da = inh[th, ii] - inh[th - 30, ii]; v0 = np.linalg.norm(eev[th - 30, ii], axis=-1); v1 = np.linalg.norm(eev[th, ii], axis=-1)
        print(f"  last 30 steps before hand-off (deceleration): EE speed {pct(v0)} -> {pct(v1)} m/s | in-hand change {pct(da)}")
    # median curve aligned at grasp
    print("  median in-hand angle vs steps after grasp start (envs still holding):")
    line = []
    for k in (0, 5, 10, 20, 40, 60, 100, 150, 200, 300):
        vals = [inh[t_grasp[i] + k, i] for i in range(N) if t_grasp[i] >= 0 and t_grasp[i] + k < T and hp[t_grasp[i] + k, i]]
        line.append(f"+{k}: {np.median(vals):.0f} (n {len(vals)})" if vals else f"+{k}: -")
    print("   ", " | ".join(line))
