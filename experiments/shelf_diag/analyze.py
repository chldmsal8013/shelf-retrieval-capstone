"""Shelf diagnosis analysis (11-27): reads run_<gear>_s<seed>[_noceil].pt from pipeline_shelf.py and writes analysis.md.

Zones (env frame) for the first loss / drop position of the gear:
  shelf1_inside: x > 0.55 and |y| < 0.405     shelf1_exit: 0.40 < x <= 0.55 and |y| < 0.50
  near_shelf2:   y > 0.45 or within 0.15 m (xy) of the peg (0, 0.62)     transit: anything else
Monitor phase codes: 0 before the first lifted grasp, 1 carrying, 2 bridge / insertion, 3 after a loss.
"Shelf contact during carry" = any monitor contact event in phase 1 between the gripper / arm / gear and a shelf-1 part
(floor, ceiling, walls). Shelf-2 and peg-base contacts are reported separately."""
import glob, os, sys
import numpy as np, torch

D = os.path.dirname(os.path.abspath(__file__))
CK = {"medium": "model_4600", "large": "model_5700", "small": "model_6500"}
S1 = ("shelf_floor", "shelf_ceiling", "shelf_left_wall", "shelf_right_wall", "shelf_back_wall")
PH = ("before lift", "carry", "bridge/insert", "after loss")
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def zone(p):
    x, y = p[..., 0], p[..., 1]
    z = np.full(x.shape, "transit", dtype=object)
    ns2 = (y > 0.45) | (np.hypot(x, y - 0.62) < 0.15)
    z[ns2] = "near_shelf2"
    z[(x > 0.40) & (x <= 0.55) & (np.abs(y) < 0.50)] = "shelf1_exit"
    z[(x > 0.55) & (np.abs(y) < 0.405)] = "shelf1_inside"
    return z


def pct(a, b): return f"{100 * a / b:.1f}%" if b else "–"
def q(v): return "–" if len(v) == 0 else "/".join(f"{x:.0f}" for x in np.percentile(v, [10, 50, 90]))


def load(g, s, nc):
    f = os.path.join(D, f"run_{g}_s{s}{'_noceil' if nc else ''}.pt")
    return torch.load(f, weights_only=False) if os.path.exists(f) else None


tot = {}  # per gear, pooled over seeds (with ceiling)
for g in ("medium", "large", "small"):
    runs = [r for r in (load(g, s, 0) for s in (42, 7)) if r is not None]
    if not runs: continue
    P(f"\n## {g} ({CK[g]}), seeds {[r['seed'] for r in runs]}, 256 envs each, with ceiling\n")
    A = {}
    for k in ("lift_ever", "seated", "term", "t_hand", "t_loss", "loss_phase", "inhand_lift"):
        A[k] = np.concatenate([r[k].numpy() for r in runs])
    A["hand_ang"] = np.concatenate([r["hand"][:, 3].numpy() for r in runs])
    A["loss_pos"] = np.concatenate([r["loss_pos"].numpy() for r in runs]); A["drop_pos"] = np.concatenate([r["drop_pos"].numpy() for r in runs])
    names = runs[0]["mon"]["box_names"]; N = len(A["seated"]); off = np.repeat(np.arange(len(runs)) * 256, 1)
    ev = np.concatenate([np.c_[r["mon"]["events"].numpy()[:, :1] + 256 * i, r["mon"]["events"].numpy()[:, 1:]] for i, r in enumerate(runs)])
    L, H, S = A["lift_ever"].astype(bool), A["t_hand"] >= 0, A["seated"].astype(bool)
    lost = A["t_loss"] >= 0; drop = A["term"] == 2
    P(f"Funnel: lifted {pct(L.sum(), N)} | handed off {pct(H.sum(), N)} | seated {pct(S.sum(), N)} | object_dropping termination {pct(drop.sum(), N)} | first loss (carry or bridge, out of hand >= 5 steps after a lifted grasp) {pct(lost.sum(), N)}")

    # 1a. where the gear is lost
    P("\n**Where the gear is lost** (first loss position; drops = object_dropping termination position)\n")
    P("| | shelf1_inside | shelf1_exit | transit | near_shelf2 | total |\n|---|---|---|---|---|---|")
    for lbl, m, pos in (("first loss, during carry", lost & (A["loss_phase"] == 0), A["loss_pos"]),
                        ("first loss, during bridge", lost & (A["loss_phase"] == 1), A["loss_pos"]),
                        ("drop termination", drop & ~np.isnan(A["drop_pos"][:, 0]), A["drop_pos"])):
        zz = zone(pos[m]); n = m.sum()
        P(f"| {lbl} | " + " | ".join(f"{(zz == z).sum()} ({pct((zz == z).sum(), n)})" for z in ("shelf1_inside", "shelf1_exit", "transit", "near_shelf2")) + f" | {n} |")
    nl = (~L).sum()
    P(f"\nNever lifted (no grasp): {nl} ({pct(nl, N)}).")

    # 1b. contacts
    P("\n**Shelf contacts** (rising-edge events; % of envs with >= 1 event in that phase; edge = within 1.5 cm of 2+ faces)\n")
    P("| part | group | phase | envs | events | edge share | typical point (x, y, z) |\n|---|---|---|---|---|---|---|")
    rows = []
    for bi, bn in enumerate(names):
        for gi, gn in enumerate(("gripper", "arm", "gear")):
            for ph in range(4):
                m = (ev[:, 2] == bi) & (ev[:, 1] == gi) & (ev[:, 4] == ph)
                if m.sum() == 0: continue
                ne = len(np.unique(ev[m, 0])); rows.append((ne, bn, gn, ph, m.sum(), ev[m, 8].mean(), np.median(ev[m, 5:8], 0)))
    for ne, bn, gn, ph, k, ed, med in sorted(rows, key=lambda r: -r[0]):
        if ne < max(3, 0.02 * N): continue
        P(f"| {bn} | {gn} | {PH[ph]} | {pct(ne, N)} | {k} | {ed * 100:.0f}% | ({med[0]:.2f}, {med[1]:.2f}, {med[2]:.2f}) |")

    # 1c. touched vs untouched during carry
    s1i = [names.index(b) for b in S1 if b in names]
    carry_ev = ev[(ev[:, 4] == 1) & np.isin(ev[:, 2], s1i)]
    T = np.zeros(N, bool); T[np.unique(carry_ev[:, 0]).astype(int)] = True
    Tc = np.zeros(N, bool); Tc[np.unique(carry_ev[carry_ev[:, 2] == names.index("shelf_ceiling"), 0]).astype(int)] = True
    pre = ev[(ev[:, 4] == 0) & np.isin(ev[:, 2], s1i) & (ev[:, 1] <= 1) & (ev[:, 2] != names.index("shelf_floor"))]
    Tp = np.zeros(N, bool); Tp[np.unique(pre[:, 0]).astype(int)] = True
    P("\n**Episodes with vs without shelf-1 contact** (among lifted envs)\n")
    gw = ev[(ev[:, 4] == 0) & (ev[:, 1] == 2) & np.isin(ev[:, 2], [names.index(b) for b in ("shelf_left_wall", "shelf_right_wall", "shelf_back_wall")])]
    Tg = np.zeros(N, bool); Tg[np.unique(gw[:, 0]).astype(int)] = True
    P("| group | envs | in-hand at lift p10/50/90 (°) | handed off | in-hand at hand-off p10/50/90 (°) | in-hand change lift→hand-off p50 (°) | hand-off in-hand <= 15° | lost in carry/bridge | seated |\n|---|---|---|---|---|---|---|---|---|")
    for lbl, m in (("touched shelf 1 during carry", L & T), ("no shelf-1 contact during carry", L & ~T), ("  of which: ceiling touched during carry", L & Tc),
                   ("gripper/arm touched ceiling or walls before lift", L & Tp), ("no gripper/arm ceiling/wall contact before lift", L & ~Tp),
                   ("gear pushed against a wall before lift", L & Tg), ("gear never touched a wall before lift", L & ~Tg)):
        n = m.sum(); h = m & H
        P(f"| {lbl} | {n} | {q(A['inhand_lift'][m])} | {pct(h.sum(), n)} | {q(A['hand_ang'][h])} | {np.median(A['hand_ang'][h] - A['inhand_lift'][h]) if h.any() else float('nan'):+.0f} | {pct((h & (A['hand_ang'] <= 15)).sum(), h.sum())} | {pct((m & lost).sum(), n)} | {pct((m & S).sum(), n)} |")
    # loss right after a contact: contact event (any group, shelf 1) within 15 steps before the first loss
    near = np.zeros(N, bool)
    for e_, t_ in zip(carry_ev[:, 0].astype(int), carry_ev[:, 3]):
        if lost[e_] and 0 <= A["t_loss"][e_] - t_ <= 15: near[e_] = True
    P(f"\nFirst losses with a shelf-1 contact in the 15 steps before: {near.sum()} of {lost.sum()} ({pct(near.sum(), lost.sum())}).")
    tot[g] = dict(N=N, L=L, S=S, T=T, Tg=Tg, lost=lost, near=near, drop=drop)

    # ceiling removed
    nc = [r for r in (load(g, s, 1) for s in (42, 7)) if r is not None]
    if nc:
        def fun(rs):
            Lx = np.concatenate([r["lift_ever"].numpy() for r in rs]); Sx = np.concatenate([r["seated"].numpy() for r in rs])
            Hx = np.concatenate([r["t_hand"].numpy() for r in rs]) >= 0; lx = np.concatenate([r["t_loss"].numpy() for r in rs]) >= 0
            ha = np.concatenate([r["hand"][:, 3].numpy() for r in rs])
            return Lx.mean(), Hx.mean(), lx.mean(), Sx.mean(), np.median(ha[Hx]) if Hx.any() else np.nan, [100 * r["seated"].float().mean().item() for r in rs]
        a_, b_ = fun(runs), fun(nc)
        P("\n**Ceiling removed (same policy, same seeds)**\n\n| | lifted | handed off | first loss | seated | in-hand at hand-off p50 | seated per seed |\n|---|---|---|---|---|---|---|")
        for lbl, v in (("with ceiling", a_), ("no ceiling", b_)):
            P(f"| {lbl} | {100 * v[0]:.1f}% | {100 * v[1]:.1f}% | {100 * v[2]:.1f}% | {100 * v[3]:.1f}% | {v[4]:.0f}° | {', '.join(f'{x:.1f}' for x in v[5])} |")
        tot[g].update(nc_seat=b_[3], c_seat=a_[3])

P("\n## Share of the loss explained by the shelf\n")
P("| gear | not seated | lost right after a shelf-1 contact | excess failures of carry-contact episodes (vs no-contact rate) | gain from removing the ceiling | excess failures of wall-pushed grasps (vs never-touched rate, upper bound) |\n|---|---|---|---|---|---|")
for g, t in tot.items():
    fail = (~t["S"]).sum(); n_t = (t["L"] & t["T"]).sum(); n_u = (t["L"] & ~t["T"]).sum()
    r_t = t["S"][t["L"] & t["T"]].mean() if n_t else np.nan; r_u = t["S"][t["L"] & ~t["T"]].mean() if n_u else np.nan
    exc = max(0.0, n_t * (r_u - r_t)) if n_t and n_u else 0.0
    gain = (t.get("nc_seat", np.nan) - t.get("c_seat", np.nan)) * t["N"]
    m1, m0 = t["L"] & t["Tg"], t["L"] & ~t["Tg"]; ew = max(0.0, m1.sum() * (t["S"][m0].mean() - t["S"][m1].mean()))
    P(f"| {g} | {fail} | {t['near'].sum()} ({pct(t['near'].sum(), fail)}) | {exc:.0f} ({pct(exc, fail)}) | {gain:+.0f} envs ({pct(gain, fail)}) | {ew:.0f} ({pct(ew, fail)}) |")
open(os.path.join(D, "analysis.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
