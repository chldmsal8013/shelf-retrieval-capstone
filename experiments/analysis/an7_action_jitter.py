import torch
import sys
D=torch.load(sys.argv[1])
A=D["a"].double(); dt=D["dt"]; T,N,F=A.shape
a=A[...,0:7]; pa=A[...,7:14]; q=A[...,20:26]; qd=A[...,26:32]
gz,fj,fvel,dist,rew,reset,cur=[A[...,32+i] for i in range(7)]
valid=(reset==0)&(cur>1)          # Δa valid (prev_action from same episode)
da=a-pa
names=["pan","lift","elbow","w1","w2","w3","grip"]
print("steps",T,"envs",N,"dt",dt)
print("\n|a| (arm unclipped) percentiles per dim:")
for j in range(7):
    x=a[...,j][valid].abs()
    print(f" {names[j]:5s} p50 {x.median():.2f} p95 {x.quantile(.95):.2f} max {x.max():.2f}  frac>1 {(x>1).double().mean():.2f}")
def phase(m,label):
    m=m&valid
    s=(da[m]**2)
    print(f"\n[{label}] n={int(m.sum())}  sum dA^2/step mean {s.sum(1).mean():.3f} (arm {s[:,:6].sum(1).mean():.3f}, grip {s[:,6].mean():.3f})")
    print("  rms dA per dim:"," ".join(f"{names[j]} {s[:,j].mean().sqrt():.3f}" for j in range(7)))
    print("  arm target jitter rms (rad/step, x0.5):", " ".join(f"{0.5*s[:,j].mean().sqrt():.3f}" for j in range(6)))
    print("  arm joint vel rms (rad/s):", " ".join(f"{qd[...,j][m].pow(2).mean().sqrt():.3f}" for j in range(6)))
lifted=gz>0.245
phase(torch.ones_like(valid),"all")
phase(~lifted&(cur<60),"approach (t<60, not lifted)")
phase(rew>0,"held+lifted (v2.1 rew)")
phase(lifted&(rew==0),"lifted not held")
# oscillation: lag-1 autocorr of Δa within episodes during hold
m=(rew>0)&valid; m2=m[1:]&m[:-1]
x=da[1:][m2][:,:6]; y=da[:-1][m2][:,:6]
print("\nlag-1 corr of dA (held, arm):"," ".join(f"{torch.corrcoef(torch.stack([x[:,j],y[:,j]]))[0,1]:.2f}" for j in range(6)))
# high-frequency share: deviation from 5-step centered mean during hold
k=5; ker=torch.ones(k,dtype=torch.double)/k
hf=[];tot=[]
for j in range(6):
    s=a[...,j].T.unsqueeze(1)                      # N,1,T
    sm=torch.nn.functional.conv1d(s,ker.view(1,1,k),padding=k//2).squeeze(1).T
    d=(a[...,j]-sm)[m]; hf.append(d.pow(2).mean().sqrt())
print("hold: rms of a minus 5-step moving avg (fast part, action units):"," ".join(f"{v:.3f}" for v in hf))
# offline EMA filter effect (open loop, same actions)
print("\nOffline EMA a_f = alpha*a + (1-alpha)*a_f_prev on logged actions (open-loop, NOT closed-loop):")
for al in [1.0,0.7,0.5,0.3,0.2]:
    af=torch.zeros_like(a); af[0]=a[0]
    for t in range(1,T):
        r=(reset[t]>0)|(cur[t]<=1)
        af[t]=torch.where(r[:,None],a[t],al*a[t]+(1-al)*af[t-1])
    daf=(af[1:]-af[:-1]); mm=(m[1:]&valid[1:])
    print(f" alpha {al:.1f}: hold arm sum dA^2 {daf[mm][:,:6].pow(2).sum(1).mean():.3f}  delay ~{(1-al)/al:.1f} steps ({(1-al)/al*dt*1000:.0f} ms)")
# penalty scale: per-step positive reward when held+lifted
print("\nheld steps per env-step frac", float(m.double().mean()))
