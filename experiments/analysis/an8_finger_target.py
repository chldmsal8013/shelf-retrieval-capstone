"""Finger target / blow-up stats from an eval_actlog dump. Usage: python an8_finger_target.py <log.pt>..."""
import sys, torch
for p in sys.argv[1:]:
    A = torch.load(p)["a"].double()
    g = A[..., 6]; raw = 0.4 + 0.4 * g; fj = A[..., 33]; reset = A[..., 37]
    blow = A[..., 26:32].abs().amax(-1) > 50                          # arm joint speed > 50 rad/s
    ok = ~blow.cumsum(0).bool()                                         # steps before any blow-up in that env
    s = f"{p.split('/')[-1]:28s} raw<0 {100*(raw[ok]<0).double().mean():5.2f}%  raw<-0.4 {100*(raw[ok]<-0.4).double().mean():5.3f}%"
    if A.shape[-1] > 39:
        app = A[..., 39]; lim = A[0, 0, 40:42]
        s += f" | applied min {app[ok].min():.3f} max {app[ok].max():.3f} (limits {lim[0]:.3f},{lim[1]:.3f})"
    s += f" | fj<-0.05 {100*(fj[ok]<-0.05).double().mean():5.3f}% fj min {fj[ok].min():.3f} | blow-up envs {int(blow.any(0).sum())}/{A.shape[1]}"
    print(s)
