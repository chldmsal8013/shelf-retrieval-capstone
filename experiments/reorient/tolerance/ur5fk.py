"""UR5 forward kinematics (standard DH) + EE point (wrist_3 + 0.13 m along tool z), batched torch; the base transform
(yaw, z) is fitted to recorded (q, ee) pairs in check mode. Used by make_perturbed.py (IK by damped least squares)."""
import torch, math
DH_D = (0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823)
DH_A = (0.0, -0.425, -0.39225, 0.0, 0.0, 0.0)
DH_AL = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)
def _T(th, d, a, al):
    ct, st = torch.cos(th), torch.sin(th); ca, sa = math.cos(al), math.sin(al)
    z, o = torch.zeros_like(th), torch.ones_like(th)
    return torch.stack([torch.stack([ct, -st * ca, st * sa, a * ct], -1), torch.stack([st, ct * ca, -ct * sa, a * st], -1),
                        torch.stack([z, z + sa, z + ca, z + d], -1), torch.stack([z, z, z, o], -1)], -2)
def fk(q, base_yaw=0.0, base_z=0.0, tool=0.13):
    """q (N, 6) -> (N, 4, 4) pose of the EE point (rotation = wrist_3 / tool frame)."""
    N = q.shape[0]; c, s = math.cos(base_yaw), math.sin(base_yaw)
    T = torch.eye(4, dtype=q.dtype, device=q.device).repeat(N, 1, 1)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1], T[:, 2, 3] = c, -s, s, c, base_z
    for i in range(6):
        T = T @ _T(q[:, i], DH_D[i], DH_A[i], DH_AL[i])
    E = torch.eye(4, dtype=q.dtype, device=q.device).repeat(N, 1, 1); E[:, 2, 3] = tool
    return T @ E
