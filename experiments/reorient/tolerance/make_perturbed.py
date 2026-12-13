"""Tolerance study (12-01): perturbed InsertFromBridge start states. Source: held-out bridge-end core states
(reorient/target/bridge_test_core.pt, the states the scripted bridge left well: held, tilt < 10, xy < 4 mm, |z - 0.48| < 1 cm).
One factor at a time, applied to the gripper and the gear together as one rigid body (the grasp is unchanged):
- tilt T deg: rotation by T about a horizontal axis through the gear root, random azimuth per state;
- xy D mm: translation by D in a random horizontal direction;
- height H cm: translation by H along z.
The arm joints for the moved EE pose come from damped-least-squares IK on the UR5 DH model (ur5fk.py, base yaw pi; matches the
recorded EE points to 0.001 mm), started from the recorded joints; finger joints as recorded. States whose IK residual is
> 0.5 mm / 0.2 deg are dropped (reported). Output: the bridge-record format read by mdp.reset_held_from_states.
usage: python make_perturbed.py [--wide | --yaw]  -> perturbed/<name>.pt for every condition"""
import math, os, torch
from ur5fk import fk
torch.manual_seed(0)
H = os.path.dirname(os.path.abspath(__file__))
S = torch.load(os.path.join(H, "../target/bridge_test_core.pt"), weights_only=False)
YAW = math.pi
def q2R(q):  # wxyz -> R
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)
def R2q(R):
    w = torch.sqrt(torch.clamp(1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], min=1e-12)) / 2
    q = torch.stack([w, (R[:, 2, 1] - R[:, 1, 2]) / (4 * w), (R[:, 0, 2] - R[:, 2, 0]) / (4 * w), (R[:, 1, 0] - R[:, 0, 1]) / (4 * w)], 1)
    return q / q.norm(dim=1, keepdim=True)
def axis_angle(ax, ang):
    K = torch.zeros(ax.shape[0], 3, 3, dtype=ax.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]
    a = ang[:, None, None]
    return torch.eye(3, dtype=ax.dtype) + torch.sin(a) * K + (1 - torch.cos(a)) * K @ K
def rot_err(Rc, Rt):  # axis-angle vector of Rt Rc^T
    E = Rt @ Rc.transpose(1, 2)
    v = torch.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], 1) / 2
    s = v.norm(dim=1, keepdim=True).clamp(max=1.0); c = ((E.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2)[:, None]
    ang = torch.atan2(s, c)
    return torch.where(s > 1e-9, v / s.clamp(min=1e-12) * ang, v)
def ik(q0, Tt, iters=200, lam=1e-3):
    q = q0.clone()
    for _ in range(iters):
        T = fk(q, YAW)
        e = torch.cat([Tt[:, :3, 3] - T[:, :3, 3], rot_err(T[:, :3, :3], Tt[:, :3, :3])], 1)
        if e.abs().max() < 1e-7: break
        J = torch.zeros(q.shape[0], 6, 6, dtype=q.dtype)
        for j in range(6):
            dq = torch.zeros_like(q); dq[:, j] = 1e-6; T2 = fk(q + dq, YAW)
            J[:, :3, j] = (T2[:, :3, 3] - T[:, :3, 3]) / 1e-6; J[:, 3:, j] = rot_err(T[:, :3, :3], T2[:, :3, :3]) / 1e-6
        Jt = J.transpose(1, 2)
        q = q + (Jt @ torch.linalg.solve(J @ Jt + lam * torch.eye(6, dtype=q.dtype), e[:, :, None]))[:, :, 0]
    T = fk(q, YAW)
    return q, (Tt[:, :3, 3] - T[:, :3, 3]).norm(dim=1), rot_err(T[:, :3, :3], Tt[:, :3, :3]).norm(dim=1)
def tilt_deg(gq):
    return torch.rad2deg(torch.acos((1 - 2 * (gq[:, 1] ** 2 + gq[:, 2] ** 2)).clamp(-1, 1)))
q0 = S["q"][:, :6].double(); n = len(q0)
T0 = fk(q0, YAW); g0 = S["gear"].double(); Rg0 = q2R(S["gear_quat"].double())
print("source states", n, "| FK vs recorded EE max err mm", round(((T0[:, :3, 3] - S["ee"].double()).norm(dim=1).max() * 1e3).item(), 4))
import sys
if "--yaw" in sys.argv:  # 12-01: rotation about the vertical axis through the gear root (mostly wrist 3; the gear is ~round)
    conds = [(f"yaw{y}", y, 0, 0) for y in (30, 90, 180)]
elif "--wide" in sys.argv:  # 12-01: the first set (up to 15 deg / 8 mm / 4 cm) barely moved the success rate -> wider errors
    conds = [(f"tilt{t}", t, 0, 0) for t in (20, 30, 45)] + [(f"xy{d}", 0, d, 0) for d in (12, 20, 30)] + \
            [(f"z{'+' if h > 0 else ''}{h}", 0, 0, h) for h in (6, -6, -8, -10)]
else:
    conds = [("base", 0, 0, 0)] + [(f"tilt{t}", t, 0, 0) for t in (2, 5, 10, 15)] + [(f"xy{d}", 0, d, 0) for d in (2, 4, 8)] + \
            [(f"z{'+' if h > 0 else ''}{h}", 0, 0, h) for h in (1, -1, 2, -2, 4, -4)]
os.makedirs(os.path.join(H, "perturbed"), exist_ok=True)
for name, t, dmm, hcm in conds:
    az = torch.rand(n, dtype=torch.float64) * 2 * math.pi
    ax = torch.stack([torch.cos(az), torch.sin(az), torch.zeros(n, dtype=torch.float64)], 1)
    if name.startswith("yaw"):
        ax = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64).repeat(n, 1)
    R = axis_angle(ax, torch.full((n,), math.radians(t), dtype=torch.float64))
    az2 = torch.rand(n, dtype=torch.float64) * 2 * math.pi
    dp = torch.stack([torch.cos(az2) * dmm / 1000, torch.sin(az2) * dmm / 1000, torch.full((n,), hcm / 100, dtype=torch.float64)], 1)
    Tt = T0.clone()
    Tt[:, :3, :3] = R @ T0[:, :3, :3]
    Tt[:, :3, 3] = (R @ (T0[:, :3, 3] - g0)[:, :, None])[:, :, 0] + g0 + dp
    g = g0 + dp; Rg = R @ Rg0
    q, ep, er = ik(q0, Tt) if name != "base" else (q0, torch.zeros(n), torch.zeros(n))
    if name.startswith("yaw"):  # seed the IK with wrist 3 turned by -/+ yaw; keep the converged solution with the smaller joint change
        best = None
        for sg in (-1.0, 1.0):
            qs = q0.clone(); qs[:, 5] += sg * math.radians(t)
            qi, epi, eri = ik(qs, Tt)
            cost = (qi - q0).abs().sum(1) + 1e3 * ((epi > 5e-4) | (eri > math.radians(0.2))).double()
            best = (qi, epi, eri, cost) if best is None else tuple(torch.where((cost < best[3])[:, None] if x.dim() == 2 else cost < best[3], x, y)
                                                                    for x, y in zip((qi, epi, eri, cost), best))
        q, ep, er = best[:3]
    ok = (ep < 5e-4) & (er < math.radians(0.2)) & ((q - q0).abs()[:, :5].max(dim=1).values < 2.0) & (q.abs().max(dim=1).values < 2 * math.pi)
    out = {k: (v[ok] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v) for k, v in S.items()}
    qq = S["q"].clone().double(); qq[:, :6] = q
    out["q"] = qq[ok].float(); out["gear"] = g[ok].float(); out["gear_quat"] = R2q(Rg)[ok].float(); out["qd"] = torch.zeros_like(out["q"])
    out["ee"] = Tt[ok, :3, 3].float(); out["ee_quat"] = R2q(Tt[:, :3, :3])[ok].float()
    tl = tilt_deg(out["gear_quat"]); xy = (out["gear"][:, :2] - torch.tensor([0.0, 0.62])).norm(dim=1) * 1000
    torch.save(out, os.path.join(H, "perturbed", f"{name}.pt"))
    jump = (q[ok] - q0[ok]).abs().max(dim=1).values
    print(f"{name:7s} kept {int(ok.sum())}/{n} | gear tilt p50/p90 {tl.median():.2f}/{tl.quantile(.9):.2f} | xy mm p50/p90 {xy.median():.2f}/{xy.quantile(.9):.2f}"
          f" | z p50 {out['gear'][:, 2].median():.4f} | max joint change p50/max {jump.median():.3f}/{jump.max():.3f} rad")
