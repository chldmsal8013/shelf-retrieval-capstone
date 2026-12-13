"""Release-state distributions from pipeline runs (pipeline/<tag>_s<seed>.pt): rel = (gear z, xy mm, tilt deg, step) at the
auto-release step, split by outcome. usage: python rel_pipe_stats.py scripted allrl"""
import sys, torch, numpy as np
def q(x): x=np.asarray(x,float); return "n/a" if len(x)==0 else "[" + ", ".join(f"{v:.2f}" for v in np.percentile(x,[10,50,90])) + "]"
for tag in sys.argv[1:]:
    A={k:[] for k in ("z","xy","tilt","dt","seat","drop","rel")}
    for s in (42,7,123,1001,2002):
        d=torch.load(f"pipeline/{tag}_s{s}.pt",weights_only=False)
        H=d["t_hand"]>=0; R=d["t_rel"]>=0
        A["rel"].append(R[H]); A["seat"].append(d["seated"][H].bool()); A["drop"].append((d["term"][H]==2))
        A["z"].append(d["rel"][H][:,0]); A["xy"].append(d["rel"][H][:,1]); A["tilt"].append(d["rel"][H][:,2]); A["dt"].append((d["t_rel"]-d["t_hand"])[H].float())
    A={k:torch.cat(v) for k,v in A.items()}; R=A["rel"]; S=A["seat"]; D=A["drop"]
    print(f"== {tag}: handed off {len(R)} | released {int(R.sum())} ({R.float().mean()*100:.1f}%) | seated {int(S.sum())} | drops {int(D.sum())} (never released {int((D&~R).sum())}, after release {int((D&R).sum())})")
    print(f"   seated among released {int((S&R).sum())}/{int(R.sum())} = {(S&R).sum()/R.sum()*100:.1f}% | seated without release {int((S&~R).sum())}")
    for name,m in (("released+seated",R&S),("released+failed",R&~S)):
        print(f"   {name:16s} n {int(m.sum()):4d} | z {q(A['z'][m])} | xy mm {q(A['xy'][m])} | tilt {q(A['tilt'][m])} | steps after handoff {q(A['dt'][m])}")
