"""Grasp quality at grasp time and arm motion at slip onset: lost vs held episodes.
Usage: python an11_slip_onset.py <eps.pt>  (needs <eps>_loss.pt from an10)"""
import sys, torch
R = torch.load(sys.argv[1]); rows = R["rows"]; C = {k: i for i, k in enumerate(R["cols"])}
L = torch.load(sys.argv[1].replace(".pt", "_loss.pt"))
dt = 0.02
q = lambda xs: [round(sorted(xs)[int(p*(len(xs)-1))], 3) for p in (0.1, 0.5, 0.9)] if xs else []
grp = {"lost": [], "held": []}
k = 0
for d, S in rows:
    if not d["now"]:
        continue
    e = L[k]; k += 1
    g = lambda c: S[:, C[c]]
    t0 = d["t_now"]
    w = slice(t0, min(t0 + 5, len(S)))                         # first 5 steps of the lifted grasp
    ee = torch.stack([g("ex"), g("ey"), g("ez")], 1)
    v = (ee[1:] - ee[:-1]) / dt; a = (v[1:] - v[:-1]) / dt     # EE speed / accel (finite differences)
    rec = dict(fj0=float(g("fj")[w].mean()), dist0=float(g("dist")[w].mean()),
               dz0=float((g("gz") - g("ez"))[w].mean()))
    if e["cat"] == "lost":
        tl = e["t_loss"]
        held = ((g("now") > 0) | (g("grasp") > 0)).nonzero().flatten()
        held = held[held < tl]
        ts = int(held[-1]) if len(held) else t0                 # last step the hand still had it = slip onset
        rec.update(t_slip=ts - t0, z_slip=float(g("gz")[ts]),
                   v_slip=float(v[max(ts - 3, 0):ts + 1].norm(dim=1).max()),
                   a_slip=float(a[max(ts - 3, 0):ts].norm(dim=1).max()) if ts > 0 else 0.0,
                   fj_slip=float(g("fj")[ts]))
        grp["lost"].append(rec)
    else:
        # reference: typical EE motion while holding (from t0+5 to end)
        s = slice(t0 + 5, len(S) - 1)
        if len(v[s]) > 5:
            rec.update(v_hold=float(v[s].norm(dim=1).median()), v_hold_max=float(v[s].norm(dim=1).max()),
                       a_hold=float(a[t0 + 5:len(S) - 2].norm(dim=1).median()),
                       a_hold_max=float(a[t0 + 5:len(S) - 2].norm(dim=1).max()))
        grp["held"].append(rec)
for name, rs in grp.items():
    print(f"== {name}: {len(rs)}")
    print("  at grasp (first 5 lifted steps): finger joint", q([r["fj0"] for r in rs]), " gear-EE dist", q([r["dist0"] for r in rs]),
          " gear z - EE z", q([r["dz0"] for r in rs]))
lost = grp["lost"]; held = [r for r in grp["held"] if "v_hold" in r]
print("\nslip onset (lost): steps after grasp", q([r["t_slip"] for r in lost]), " gear z", q([r["z_slip"] for r in lost]),
      " finger", q([r["fj_slip"] for r in lost]))
print("  EE speed max over the 4 steps before slip [m/s]:", q([r["v_slip"] for r in lost]))
print("  EE accel max over the 4 steps before slip [m/s2]:", q([r["a_slip"] for r in lost]))
print("held episodes, whole hold: EE speed median", q([r["v_hold"] for r in held]), " max", q([r["v_hold_max"] for r in held]))
print("                          EE accel median", q([r["a_hold"] for r in held]), " max", q([r["a_hold_max"] for r in held]))
