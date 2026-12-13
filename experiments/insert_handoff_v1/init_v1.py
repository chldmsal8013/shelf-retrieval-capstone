"""Starting checkpoint for InsertFromHandoff V1 (11-29) from a V0 checkpoint (attempt 2 model_4800, the one that learned to
turn the gear): V1 has no gripper output and no gripper entry in the last-action observation.
- actor + critic first layer: drop input column 40 (V0 obs: actions 34-40, the gripper action is 40) -> 46 -> 45 inputs;
- actor last layer, bias and std_param: drop output row 6 (gripper) -> 7 -> 6 outputs;
- Adam moments cut the same way. All other weights unchanged, so the arm part of the policy is the V0 policy.
usage: python init_v1.py <v0_model.pt> <out.pt>"""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
c = torch.load(src, map_location="cpu", weights_only=False)
keep_in = [i for i in range(46) if i != 40]
def cut(v):
    if v.dim() == 2 and v.shape == (256, 46): return v[:, keep_in]
    if v.dim() == 2 and v.shape == (7, 64): return v[:6]
    if v.dim() == 1 and v.shape == (7,): return v[:6]
    return v
for sd in ("actor_state_dict", "critic_state_dict"):
    for k in list(c[sd]): c[sd][k] = cut(c[sd][k])
n = 0
for st in c["optimizer_state_dict"]["state"].values():
    for k in ("exp_avg", "exp_avg_sq"):
        if k in st:
            new = cut(st[k]); n += int(new.shape != st[k].shape); st[k] = new
A = c["actor_state_dict"]
torch.save(c, dst)
print("init", dst, "| actor in", tuple(A["mlp.0.weight"].shape), "out", tuple(A["mlp.6.weight"].shape), "| critic in", tuple(c["critic_state_dict"]["mlp.0.weight"].shape),
      "| std", [round(x, 3) for x in A["distribution.std_param"].tolist()], "| adam cut", n, "| iter", c["iter"])
