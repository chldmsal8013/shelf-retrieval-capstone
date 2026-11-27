import numpy as np
D = dict(d1=0.089159, a2=-0.425, a3=-0.39225, d4=0.10915, d5=0.09465, d6=0.0823)
DH = [(D["d1"], 0, np.pi/2), (0, D["a2"], 0), (0, D["a3"], 0), (D["d4"], 0, np.pi/2), (D["d5"], 0, -np.pi/2), (D["d6"], 0, 0)]
RZPI = np.diag([-1, -1, 1, 1.0])  # URDF base_link = DH base rotated pi about z
def tf(th, d, a, al):
    c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[c, -s*ca, s*sa, a*c], [s, c*ca, -c*sa, a*s], [0, sa, ca, d], [0, 0, 0, 1]])
def fk_all(q):
    T = RZPI.copy(); Ts = [T.copy()]
    for th, (d, a, al) in zip(q, DH):
        T = T @ tf(th, d, a, al); Ts.append(T.copy())
    return Ts  # Ts[6] = flange (tool0); z axis = approach
def fk_ee(q, off=0.13):
    T = fk_all(q)[6]; return T[:3, 3] + off * T[:3, 2], T[:3, :3]
