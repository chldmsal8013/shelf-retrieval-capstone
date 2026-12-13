"""Starting checkpoint for Place-InsertFromBridge-Large-V0 (11-29) from model_3200 (Place-LowStart-Large-3Axle-V0, 43 obs, 7 actions).
1. first layer (actor + critic): + 3 zero-weight inputs for the gear axis (appended last, 43 -> 46), then the gripper entry of
   the last-action observation (input 40) dropped (-> 45, the InsertFromHandoff V1 layout);
2. actor last layer, bias and std_param: gripper output (row 6) dropped (7 -> 6);
3. axle position: model_3200's axle is at x = -0.0555 (robot frame), the new env's at x = 0 (3-axle base shifted, as the
   pipeline's BASE3AX scene). The absolute x inputs (object position x, input 24; target position x, input 27) are therefore
   0.0555 larger for the same pose relative to the axle; the first-layer bias is shifted by -0.0555 * (W[:, 24] + W[:, 27]) so
   the network sees the same thing as model_3200 (what the 11-27 pipeline did with oi[:, 24] += -0.0555; oi[:, 27] += -0.0555).
   Joint inputs need no shift: both envs measure joints from a default pose over their own axle, and the arm action offset is
   the upright pose over the env's axle in both.
Adam moments are widened / cut the same way. usage: python init_bridge.py <model_3200.pt> <out.pt>"""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
c = torch.load(src, map_location="cpu", weights_only=False)
keep_in = [i for i in range(46) if i != 40]
DX = -0.0555
for sd in ("actor_state_dict", "critic_state_dict"):
    w = c[sd]["mlp.0.weight"]; assert w.shape == (256, 43), w.shape
    c[sd]["mlp.0.bias"] = c[sd]["mlp.0.bias"] + DX * (w[:, 24] + w[:, 27])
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
print("init", dst, "| actor in", tuple(A["mlp.0.weight"].shape), "out", tuple(A["mlp.6.weight"].shape), "| std", [round(x, 3) for x in A["distribution.std_param"].tolist()], "| adam changed", n, "| iter", c["iter"])
