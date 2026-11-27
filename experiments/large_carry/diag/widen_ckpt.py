"""Widen an rsl_rl checkpoint's first layer (actor + critic) from 41 to 41+K inputs with zero weights for the new inputs
(appended last), and the Adam moments of those weights with zeros, so the policy's outputs are unchanged.
usage: python widen_ckpt.py <in.pt> <out.pt> <K>"""
import sys, torch
src, dst, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = torch.load(src, map_location="cpu", weights_only=False)
for sd in ("actor_state_dict", "critic_state_dict"):
    w = c[sd]["mlp.0.weight"]; c[sd]["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], K)], 1)
n = 0
for st in c["optimizer_state_dict"]["state"].values():
    for k in ("exp_avg", "exp_avg_sq"):
        v = st.get(k)
        if v is not None and v.dim() == 2 and v.shape[1] == 41 and v.shape[0] == 256:
            st[k] = torch.cat([v, torch.zeros(v.shape[0], K)], 1); n += 1
torch.save(c, dst)
print("widened", src, "->", dst, "| actor", tuple(c["actor_state_dict"]["mlp.0.weight"].shape), "critic", tuple(c["critic_state_dict"]["mlp.0.weight"].shape), "| adam tensors widened", n, "| iter", c["iter"])
