"""Write a URDF (+ OBJ meshes) for cuRobo from the simulation robot USD (11-28, no env change).

Reads /home/choi/ur5_robotiq_2f85.usd with pxr (headless Isaac Sim app, no physics):
  - every rigid-body link: world pose in the authored (zero-joint) configuration and its render meshes (link frame),
  - every joint: parent / child link, type, axis (USD joint axis in the child-side joint frame -> child link frame), limits.
URDF joint origin = T_parent^-1 T_child (authored poses; arm joints are 0 in the USD, checked against ur5_fk below).
The 2F-85 gripper joints become fixed joints at the authored (open, finger 0) configuration: the widest envelope.
The Robotiq base link is renamed gripper_base (the USD has two prims called base_link). Also writes the bounding box of the
3-axle gear base USD (local frame) to scene_boxes.json."""
import json, os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf

OUT = os.path.dirname(os.path.abspath(__file__))
MESH_DIR = os.path.join(OUT, "meshes"); os.makedirs(MESH_DIR, exist_ok=True)
st = Usd.Stage.Open("/home/choi/ur5_robotiq_2f85.usd")
xc = UsdGeom.XformCache(Usd.TimeCode.Default())


def M(prim):  # 4x4 world matrix, column-vector convention
    return np.array(xc.GetLocalToWorldTransform(prim), float).T


links = {}  # path -> name
for p in st.Traverse():
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        links[str(p.GetPath())] = p.GetName()
names = list(links.values())
ren = {}
for path, n in links.items():
    if n == "base_link" and "robotiq" in path.lower() or (n == "base_link" and names.count("base_link") > 1 and "/ur5/" not in path):
        ren[path] = "gripper_base"
    else:
        ren[path] = n
print("LINKS", {k: ren[k] for k in links}, flush=True)

# meshes per link, in the link frame
for path in links:
    lp = st.GetPrimAtPath(path); Mi = np.linalg.inv(M(lp)); V, F = [], []; off = 0
    for q in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
        if q != lp and q.HasAPI(UsdPhysics.RigidBodyAPI): break  # (links are not nested in this USD, but be safe)
        if not q.IsA(UsdGeom.Mesh): continue
        purpose = UsdGeom.Imageable(q).ComputePurpose()
        if purpose == "guide": continue
        m = UsdGeom.Mesh(q); pts = m.GetPointsAttr().Get(); fc = m.GetFaceVertexCountsAttr().Get(); fi = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not fc: continue
        T = Mi @ M(q); P = np.c_[np.array(pts, float), np.ones(len(pts))] @ T.T
        V.append(P[:, :3]); k = 0
        for c in fc:  # fan-triangulate
            for j in range(1, c - 1): F.append((off + fi[k], off + fi[k + j], off + fi[k + j + 1]))
            k += c
        off += len(pts)
    if V:
        V = np.concatenate(V)
        with open(os.path.join(MESH_DIR, ren[path] + ".obj"), "w") as f:
            f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V)
            f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F)
        print("MESH", ren[path], len(V), "verts", len(F), "tris", flush=True)


def rpy(R):
    sy = -R[2, 0]; cy = np.sqrt(max(0.0, 1 - sy * sy))
    if cy > 1e-6: return np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(sy, -1, 1)), np.arctan2(R[1, 0], R[0, 0])
    return np.arctan2(-R[1, 2], R[1, 1]), np.arcsin(np.clip(sy, -1, 1)), 0.0


ARM = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"}
joints = []
for p in st.Traverse():
    if not p.IsA(UsdPhysics.Joint): continue
    j = UsdPhysics.Joint(p); b0 = j.GetBody0Rel().GetTargets(); b1 = j.GetBody1Rel().GetTargets()
    if not b0 or not b1: continue  # root joint
    par, ch = str(b0[0]), str(b1[0])
    if par not in links or ch not in links: continue
    Tp, Tc = M(st.GetPrimAtPath(par)), M(st.GetPrimAtPath(ch)); T = np.linalg.inv(Tp) @ Tc
    jt = {"name": p.GetName(), "parent": ren[par], "child": ren[ch], "T": T}
    if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in ARM:
        rj = UsdPhysics.RevoluteJoint(p); ax = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[rj.GetAxisAttr().Get()]
        q1 = rj.GetLocalRot1Attr().Get(); R1 = np.array(Gf.Matrix3d(Gf.Rotation(q1)), float).T if q1 is not None else np.eye(3)
        jt.update(type="revolute", axis=(R1 @ np.array(ax, float)).tolist(),
                  lo=np.deg2rad(rj.GetLowerLimitAttr().Get()), hi=np.deg2rad(rj.GetUpperLimitAttr().Get()))
    else:
        jt["type"] = "fixed"
    if jt["name"] in ("FixedJoint",): jt["name"] = f"fixed_{jt['parent']}_{jt['child']}"
    joints.append(jt)

L = ['<?xml version="1.0"?>', '<robot name="ur5_robotiq_2f85">']
for path in links:
    n = ren[path]; mesh = os.path.join(MESH_DIR, n + ".obj")
    L.append(f'  <link name="{n}">')
    if os.path.exists(mesh):
        for tag in ("visual", "collision"):
            L.append(f'    <{tag}><geometry><mesh filename="meshes/{n}.obj"/></geometry></{tag}>')
    L.append("  </link>")
ee_parent = "wrist_3_link"
for jt in joints:
    T = jt["T"]; r, pp, y = rpy(T[:3, :3]); xyz = T[:3, 3]
    s = f'  <joint name="{jt["name"]}" type="{jt["type"]}"><parent link="{jt["parent"]}"/><child link="{jt["child"]}"/><origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" rpy="{r:.6f} {pp:.6f} {y:.6f}"/>'
    if jt["type"] == "revolute":
        a = jt["axis"]; s += f'<axis xyz="{a[0]:.6f} {a[1]:.6f} {a[2]:.6f}"/><limit lower="{jt["lo"]:.4f}" upper="{jt["hi"]:.4f}" effort="150" velocity="3.14"/>'
    L.append(s + "</joint>")
# EE point used by the env (FrameTransformer: wrist_3_link + (0, 0, 0.13))
L.append('  <link name="ee_point"/>')
L.append(f'  <joint name="ee_point_joint" type="fixed"><parent link="{ee_parent}"/><child link="ee_point"/><origin xyz="0 0 0.13" rpy="0 0 0"/></joint>')
L.append("</robot>")
open(os.path.join(OUT, "ur5_robotiq_2f85.urdf"), "w").write("\n".join(L) + "\n")
print("JOINTS", [(j["name"], j["type"], j["parent"], j["child"]) for j in joints], flush=True)

# 3-axle base bounding box (local frame of the USD)
bst = Usd.Stage.Open(sys.argv[1]) if len(sys.argv) > 1 else None
boxes = {}
if bst is not None:
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(bst.GetPseudoRoot()).ComputeAlignedRange()
    boxes["gear_base_3axle_local"] = [list(bb.GetMin()), list(bb.GetMax())]
json.dump(boxes, open(os.path.join(OUT, "scene_boxes.json"), "w"), indent=1)
print("BOXES", boxes, flush=True)
app.close()
