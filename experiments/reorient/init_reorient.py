"""Starting checkpoint for Reorient-FromHandoff-Large-V0 from InsertFromHandoff V1 model_5900 (same 45 obs / 6 actions, same
episode-start-relative arm action and scale, so the actor loads unchanged). Only the Adam learning rate in the saved optimizer
state is set to --lr (rsl_rl restores the optimizer state on resume, and with schedule=fixed the saved lr would stay).
usage: python init_reorient.py <model_5900.pt> <out.pt> <lr>"""
import sys, torch
src, dst, lr = sys.argv[1], sys.argv[2], float(sys.argv[3])
c = torch.load(src, map_location="cpu", weights_only=False)
old = [g["lr"] for g in c["optimizer_state_dict"]["param_groups"]]
for g in c["optimizer_state_dict"]["param_groups"]: g["lr"] = lr
torch.save(c, dst)
print("init", dst, "| lr", old, "->", lr, "| std", [round(x, 3) for x in c["actor_state_dict"]["distribution.std_param"].tolist()], "| iter", c["iter"])
