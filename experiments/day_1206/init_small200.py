"""12-03 E-small starting checkpoint: Small-3Axle low-start model_200 (Place-LowStart-Small-3Axle-V0: 43 obs, 7 actions, 100 % from
low starts) -> Place-InsertFromHybrid-Small-V0 layout (45 obs, 6 actions), the same conversion as experiments/insert_bridge/init_bridge.py
did for large model_3200 (CarryFix-style first-layer change), with the small gear's numbers:
1. first layer (actor + critic): + 3 zero-weight inputs for the gear axis (appended last), gripper entry of the last-action
   observation (input 40) dropped -> 45 inputs; actor last layer / bias / std_param: gripper output (row 6) dropped -> 6.
2. axle position: model_200's small axle is at x = 0.0355, the new env's at x = 0 (base shifted). Absolute x inputs (object position
   x = input 24, target x = input 27) of the same pose relative to the axle are 0.0355 larger in the old env:
   bias += 0.0355 * (W[:, 24] + W[:, 27]).
3. joint inputs (joint_pos_rel, inputs 0-5 = arm joints): the old default pose is PLACE_SMALL3AX_DEFAULT_Q, the new one the low-start
   default (1.432, -0.651, -0.525, -0.535, -1.676, 5.742). The same pose relative to the axle is q_old = q_new + S with
   S = PLACE_SMALL3AX_ARM_OFFSET - PLACE_LARGE_ARM_OFFSET (upright pre-insertion pose over each env's axle; also makes the arm action
   map to the same target), so old input = new input + (D_new + S - D_old): bias += W[:, 0:6] @ c. c is ~0 except wrist 3 (+0.06 rad)
   (for large model_3200 the same c was < 0.005 rad, which init_bridge.py left out).
Adam moments are widened / cut the same way. usage: python init_small200.py <model_200.pt> <out.pt>"""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
c = torch.load(src, map_location="cpu", weights_only=False)
DX = 0.0355
D_OLD = torch.tensor([1.3719, -0.6477, -0.5321, -0.5372, -1.6674, 5.6822])  # PLACE_SMALL3AX_DEFAULT_Q
D_NEW = torch.tensor([1.432, -0.651, -0.525, -0.535, -1.676, 5.742])  # Place-LowStart default (InsertFromBridge envs)
OFF_OLD = torch.tensor([1.3363, -0.2179, -1.0942, -0.2627, -1.5689, 5.7396])  # PLACE_SMALL3AX_ARM_OFFSET
OFF_NEW = torch.tensor([1.3919, -0.2154, -1.1039, -0.2603, -1.5652, 5.7379])  # PLACE_LARGE_ARM_OFFSET
CJ = D_NEW + (OFF_OLD - OFF_NEW) - D_OLD
keep_in = [i for i in range(46) if i != 40]
for sd in ("actor_state_dict", "critic_state_dict"):
    w = c[sd]["mlp.0.weight"]; assert w.shape == (256, 43), w.shape
    c[sd]["mlp.0.bias"] = c[sd]["mlp.0.bias"] + DX * (w[:, 24] + w[:, 27]) + w[:, 0:6] @ CJ
    c[sd]["mlp.0.weight"] = torch.cat([w, torch.zeros(256, 3)], 1)[:, keep_in]
A = c["actor_state_dict"]
for k in ("mlp.6.weight", "mlp.6.bias", "distribution.std_param"):
    A[k] = A[k][:6]
n = 0
for st in c["optimizer_state_dict"]["state"].values():
    for k in ("exp_avg", "exp_avg_sq"):
        v = st.get(k)
        if v is None: continue
        if v.shape == (256, 43): st[k] = torch.cat([v, torch.zeros(256, 3)], 1)[:, keep_in]; n += 1
        elif v.shape in ((7, 64), (7,)): st[k] = v[:6]; n += 1
torch.save(c, dst)
print("init", dst, "| actor in", tuple(A["mlp.0.weight"].shape), "out", tuple(A["mlp.6.weight"].shape), "| joint shift c", [round(x, 4) for x in CJ.tolist()],
      "| std", [round(x, 3) for x in A["distribution.std_param"].tolist()], "| adam changed", n, "| iter", c["iter"])
