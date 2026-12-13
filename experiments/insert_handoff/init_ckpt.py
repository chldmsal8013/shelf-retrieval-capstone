"""Starting checkpoint for InsertFromHandoff (11-28) from model_3200 (Place-LowStart-Large-3Axle-V0):
1. first layer (actor + critic) widened 43 -> 46 inputs, zero weights for the 3 gear-axis inputs (as large_carry/diag/widen_ckpt.py),
   Adam moments widened with zeros;
2. arm outputs (actor last layer rows 0-5, bias, std_param) multiplied by 0.1 / scale_j, so the first update starts with the
   same per-step arm move in radians (0.1 rad per unit raw, now around the start pose) and the same exploration noise in
   radians as model_3200 (std 0.09-0.18 rad); the gripper output is unchanged. Adam moments of these entries scaled to match.
usage: python init_ckpt.py <model_3200.pt> <out.pt> [--std_rad]"""
import sys, torch
SCALE = [0.25, 0.25, 0.4, 1.0, 0.8, 1.0]  # HANDOFF_ARM_SCALE (joint_pos_env_cfg.py)
src, dst = sys.argv[1], sys.argv[2]
c = torch.load(src, map_location="cpu", weights_only=False)
f = torch.tensor([0.1 / s for s in SCALE] + [1.0])
for sd in ("actor_state_dict", "critic_state_dict"):
    w = c[sd]["mlp.0.weight"]; assert w.shape[1] == 43, w.shape
    c[sd]["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 3)], 1)
A = c["actor_state_dict"]
A["mlp.6.weight"] = A["mlp.6.weight"] * f[:, None]; A["mlp.6.bias"] = A["mlp.6.bias"] * f
A["distribution.std_param"] = A["distribution.std_param"] * f
# attempt 2 (11-29): exploration noise in radians set per arm joint instead of model_3200's (wrist 1 was 0.054 rad, far too
# small to find a ~1.8 rad wrist turn): shoulders / elbow 0.1 rad, wrists 0.3 rad. std_param = target rad / scale.
STD_RAD = [0.1, 0.1, 0.1, 0.3, 0.3, 0.3]
if len(sys.argv) > 3 and sys.argv[3] == "--std_rad":
    A["distribution.std_param"][:6] = torch.tensor([r / s for r, s in zip(STD_RAD, SCALE)])
nw = ns = 0
for st in c["optimizer_state_dict"]["state"].values():
    for k, p in (("exp_avg", 1), ("exp_avg_sq", 2)):
        v = st.get(k)
        if v is None: continue
        if v.dim() == 2 and v.shape == (256, 43):
            st[k] = torch.cat([v, torch.zeros(256, 3)], 1); nw += 1
        elif v.shape == (7, 64):
            st[k] = v * (f[:, None] ** p); ns += 1
        elif v.shape == (7,):
            st[k] = v * (f ** p); ns += 1
torch.save(c, dst)
print("init", dst, "| actor in", tuple(A["mlp.0.weight"].shape), "| std", [round(x, 3) for x in A["distribution.std_param"].tolist()], "| adam widened", nw, "rescaled", ns, "| iter", c["iter"])
