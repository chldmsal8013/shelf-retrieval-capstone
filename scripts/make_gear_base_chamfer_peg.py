"""Make the place-task peg: the medium-only Factory gear base with its medium axle replaced by a thinner axle with a
conical lead-in (chamfer) at the top.

Why (experiments/2026-11-04_place_reward_draft.txt, sections 46-47): the Factory medium gear hole is r 5.0 mm and the
medium axle r 4.75-4.8 mm (0.2-0.25 mm radial clearance, ~0.5 mm chamfer). A free gear dropped 5 mm above the axle went
on only at 0 mm offset, and a scripted closed-loop IK descent holds 1-3 mm xy, so insertion was not reachable.

What: in the medium-only base (factory_gear_base_medium_only.usd), the medium axle vertices (axle at base x +20.25 mm)
are flattened onto the plate top in both the visual and the SDF collision mesh (as make_gear_base_single_axle.py does
for the other axles). A new convex mesh (collision approximation convexHull, also rendered) is added in the same rigid
body: cylinder r AXLE_R from the plate top (z 0.005) to z TOP - CHAMFER_H, then a cone frustum to r TIP_R at z TOP.
TOP 0.045 (original axle top 0.025): the 2F-85 fingertips reach ~3.2 cm below the EE while a centred grasp holds the
gear bottom ~0.8 cm below it, so on the original height the fingertips hit the plate before the gear reaches the
axle; 2 cm taller, a held gear engages ~2 cm and can be released onto it (section 47: 61/63 seated).

Usage: python scripts/make_gear_base_chamfer_peg.py [--axle_r 0.00325] [--tip_r 0.0015] [--chamfer_h 0.005] [--top 0.045] [--out ...]
Output (default): source/shelf_retrieval/shelf_retrieval/assets/factory_gear_base_medium_chamfer.usd
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--axle_r", type=float, default=0.00325)
parser.add_argument("--tip_r", type=float, default=0.0015)
parser.add_argument("--chamfer_h", type=float, default=0.005)
parser.add_argument("--top", type=float, default=0.045)
parser.add_argument("--out", default=None)
args = parser.parse_args()
app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402

ASSETS = os.path.join(os.path.dirname(__file__), "..", "source", "shelf_retrieval", "shelf_retrieval", "assets")
SRC = os.path.join(ASSETS, "factory_gear_base_medium_only.usd")
OUT = args.out or os.path.join(ASSETS, "factory_gear_base_medium_chamfer.usd")
AX_X = 0.02025  # medium axle centre (base frame, y = 0)
PLATE_TOP, TOP, R_SEL = 0.005, args.top, 0.006
N_SEG = 48

stage = Usd.Stage.Open(SRC)
body = None
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        body = prim
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    P = np.array(mesh.GetPointsAttr().Get())
    sel = (np.hypot(P[:, 0] - AX_X, P[:, 1]) < R_SEL) & (P[:, 2] > PLATE_TOP + 1e-4)
    P[sel, 2] = PLATE_TOP
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    ext = np.r_[P.min(0), P.max(0)].reshape(2, 3)
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(ext.astype(np.float32)))
    print(f"{prim.GetPath()}: flattened {sel.sum()} medium-axle points; max z now {P[:, 2].max():.4f}", flush=True)

# new axle: rings (z, r) bottom -> top, closed with centre points at both ends
rings = [(PLATE_TOP, args.axle_r), (TOP - args.chamfer_h, args.axle_r), (TOP, args.tip_r)]
a = np.linspace(0, 2 * np.pi, N_SEG, endpoint=False)
pts = [[AX_X + r * np.cos(t), r * np.sin(t), z] for z, r in rings for t in a]
c_bot, c_top = len(pts), len(pts) + 1
pts += [[AX_X, 0.0, PLATE_TOP], [AX_X, 0.0, TOP]]
faces = []
for k in range(len(rings) - 1):
    for j in range(N_SEG):
        i0, i1 = k * N_SEG + j, k * N_SEG + (j + 1) % N_SEG
        faces.append([i0, i1, i1 + N_SEG, i0 + N_SEG])
for j in range(N_SEG):
    faces.append([c_bot, (j + 1) % N_SEG, j])
    top0 = (len(rings) - 1) * N_SEG
    faces.append([c_top, top0 + j, top0 + (j + 1) % N_SEG])
axle = UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild("axle_chamfer"))
axle.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
axle.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
axle.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
P = np.array(pts)
axle.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.r_[P.min(0), P.max(0)].reshape(2, 3).astype(np.float32)))
UsdPhysics.CollisionAPI.Apply(axle.GetPrim())
UsdPhysics.MeshCollisionAPI.Apply(axle.GetPrim()).CreateApproximationAttr().Set("convexHull")
print(f"axle_chamfer: r {args.axle_r * 1000:.2f} mm (gear hole r 5.00 -> radial clearance {5.0 - args.axle_r * 1000:.2f} mm), "
      f"cone {args.chamfer_h * 1000:.1f} mm tall to tip r {args.tip_r * 1000:.2f} mm, top z {TOP}", flush=True)
stage.Export(os.path.abspath(OUT))
print("WROTE", os.path.abspath(OUT), flush=True)
os._exit(0)  # app.close() hangs in this setup
