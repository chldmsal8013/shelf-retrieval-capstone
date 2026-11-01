"""Training-side stability from tensorboard: share of iterations with value loss > 1e3 and lr at the 1e-5 floor,
plus drop-termination and action std trend. Usage: python train_stability.py <run_dir> [<run_dir>...]"""
import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for r in sys.argv[1:]:
    ea = EventAccumulator(r, size_guidance={"scalars": 0}); ea.Reload()
    tags = ea.Tags()["scalars"]
    g = lambda k: {e.step: e.value for e in ea.Scalars(k)} if k in tags else {}
    vl, lr = g("Loss/value"), g("Loss/learning_rate")
    std, drop = g("Policy/mean_std"), g("Episode_Termination/object_dropping")
    s = sorted(vl)[10:]  # skip the first 10 iterations (init_at_random_ep_len skew after resume)
    n = len(s)
    big = sum(vl[i] > 1e3 for i in s); floor = sum(lr.get(i, 1) <= 1.01e-5 for i in s)
    q = lambda d, a, b: sum(d[i] for i in s[a:b] if i in d) / max(1, len(s[a:b]))
    print(f"{r.split('/')[-1]:40s} iters {s[0]}-{s[-1]} | value loss>1e3 {100*big/n:4.1f}% | lr floor {100*floor/n:4.1f}%"
          f" | max value loss {max(vl[i] for i in s):.3g} | std {q(std,0,25):.3f}->{q(std,-25,None):.3f}"
          f" | drop term {q(drop,0,50):.3f}->{q(drop,-50,None):.3f}")
