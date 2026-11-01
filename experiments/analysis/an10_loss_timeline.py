"""When/where is the gear lost after the first lifted grasp? Usage: python an10_loss_timeline.py <eps.pt from an9 --save>"""
import sys, collections, torch
R = torch.load(sys.argv[1]); rows = R["rows"]; C = {k: i for i, k in enumerate(R["cols"])}
SEP = 0.15   # gear-EE distance that means the gear has left the hand (grasp check uses 0.10)
def first(m, start=0):
    idx = m[start:].nonzero()
    return int(idx[0]) + start if len(idx) else -1
out = []
for d, S in rows:
    if not d["now"]:
        continue
    g = lambda k: S[:, C[k]]
    t0 = d["t_now"]
    tl = first(g("dist") > SEP, t0)               # separation after the first lifted grasp
    cat = "held to end" if tl < 0 else "lost"
    e = dict(d)
    e.update(cat=cat, t_loss=tl, dt=(tl - t0) if tl >= 0 else -1)
    if tl >= 0:
        z = g("gz")[t0:tl + 1]; zmax_before = float(z.max())
        e.update(z_loss=float(g("gz")[tl]), zmax_before=zmax_before, ex_loss=float(g("ex")[tl]), ez_loss=float(g("ez")[tl]),
                 rising=bool(float(g("gz")[tl - 1]) > float(g("gz")[max(t0, tl - 6)]) + 0.01) if tl - t0 > 1 else True,
                 fj_loss=float(g("fj")[tl - 1]), ftgt_loss=float(g("ftgt")[tl - 1]),
                 opened=bool(float(g("ftgt")[max(t0, tl - 3):tl].min()) < 0.3))
    out.append(e)
def show(sel, title):
    n = len(sel)
    print(f"\n== {title}: {n} episodes")
    lost = [e for e in sel if e["cat"] == "lost"]
    print(f"   lost the gear after first lifted grasp: {len(lost)} ({100*len(lost)/max(n,1):.0f}%)   held to end: {n-len(lost)}")
    if not lost: return
    b = collections.Counter()
    for e in lost:
        dt = e["dt"]
        b["0-9 steps (right after grasp)" if dt < 10 else "10-29 steps" if dt < 30 else "30-99 steps" if dt < 100 else ">=100 steps"] += 1
    for k in ["0-9 steps (right after grasp)", "10-29 steps", "30-99 steps", ">=100 steps"]:
        print(f"   loss {k:30s}: {b[k]:4d} ({100*b[k]/len(lost):.0f}%)")
    q = lambda xs: [round(sorted(xs)[int(p*(len(xs)-1))], 3) for p in (0.1, 0.5, 0.9)]
    print("   gear z at loss  p10/50/90:", q([e["z_loss"] for e in lost]), "| max z before loss:", q([e["zmax_before"] for e in lost]))
    print("   EE x at loss    p10/50/90:", q([e["ex_loss"] for e in lost]), "(shelf front edge x=0.55)")
    print(f"   gear still rising at loss: {100*sum(e['rising'] for e in lost)/len(lost):.0f}%  | policy opened gripper (target<0.3) just before: {100*sum(e['opened'] for e in lost)/len(lost):.0f}%")
    print("   finger joint just before loss p10/50/90:", q([e["fj_loss"] for e in lost]), " target:", q([e["ftgt_loss"] for e in lost]))
show(out, "all episodes with a lifted grasp")
show([e for e in out if not e["sus"]], "momentary but NOT sustained (the gap)")
show([e for e in out if e["sus"]], "sustained")
torch.save(out, sys.argv[1].replace(".pt", "_loss.pt"))
