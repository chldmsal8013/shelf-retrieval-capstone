"""Make a three-axle gear base with the thin chamfered axle (as factory_gear_base_medium_chamfer.usd) on all three axles.

Why (11-25): the original Factory axles (r 4.75 mm, 20 mm high, 0.25 mm radial clearance to the 10 mm gear bore) cannot
be reached by a held gear (fingertips reach the plate first) and a free drop seats ~10/63 (large gear). The thin axle
(r 3.25 mm, 5 mm cone to r 1.5 mm, top 45 mm above the base origin) seats the medium and large gears 62-63/63 when
released at gear root z +33 mm. All three Factory gears have the same bore (r 5.0 mm), so the same axle fits each.

What: from the Factory base (factory_gear_base.usd), the three original axles are flattened onto the plate top
(z 0.005) in the visual and the SDF collision mesh; three convex axle meshes (convexHull, rendered) are added in the
same rigid body at x = medium_x + large_dx / 0 / small_dx (base frame, y 0). The axle spacing is wider than Factory's
(large -50.5 / small +30.5 mm from medium) by default, 5 mm each, so the gear teeth do not overlap
(Factory spacing is a meshing fit with 1.5 mm tooth overlap). Base frame and plate (150 x 75 x 5 mm) as Factory;
--plate_half_x stretches the plate ends if a gear would overhang it.

Intended layout on shelf 2 (not applied to any env yet): base yaw 0 (axle line along world x, large axle on the -x
side), medium axle at (0, 0.62), i.e. base origin at (-medium_x, 0.62, 0.30).

Usage: python scripts/make_gear_base_3axle_chamfer.py [--large_dx -0.0555] [--small_dx 0.0355] [--axle_r 0.00325]
       [--tip_r 0.0015] [--chamfer_h 0.005] [--top 0.045] [--plate_half_x 0.075] [--out ...]
Output (default): source/shelf_retrieval/shelf_retrieval/assets/factory_gear_base_3axle_chamfer.usd
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--medium_x", type=float, default=0.02025, help="medium axle x in the base frame (Factory)")
parser.add_argument("--large_dx", type=float, default=-0.0555, help="large axle x relative to the medium axle")
parser.add_argument("--small_dx", type=float, default=0.0355, help="small axle x relative to the medium axle")
parser.add_argument("--axle_r", type=float, default=0.00325)
parser.add_argument("--tip_r", type=float, default=0.0015)
parser.add_argument("--chamfer_h", type=float, default=0.005)
parser.add_argument("--top", type=float, default=0.045)
parser.add_argument("--plate_half_x", type=float, default=None, help="stretch the plate ends to +-this (default: keep 0.075)")
parser.add_argument("--out", default=None)
args = parser.parse_args()
app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402

ASSETS = os.path.join(os.path.dirname(__file__), "..", "source", "shelf_retrieval", "shelf_retrieval", "assets")
SRC = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_base.usd"
OUT = args.out or os.path.join(ASSETS, "factory_gear_base_3axle_chamfer.usd")
FACTORY_AXLES = (-0.03025, 0.02025, 0.05075)  # original large / medium / small axle centres (y = 0)
PLATE_TOP, R_SEL, N_SEG = 0.005, 0.006, 48
GEAR_R = {"large": 0.031, "medium": 0.021, "small": 0.011}  # gear outer radius (tooth tips), measured from the meshes
AX = {"large": args.medium_x + args.large_dx, "medium": args.medium_x, "small": args.medium_x + args.small_dx}

# --- checks: tooth overlap between neighbouring gears, gears on the plate
print(f"axles (base frame x): " + ", ".join(f"{k} {v * 1000:.2f} mm" for k, v in AX.items()), flush=True)
for a, b in (("large", "medium"), ("medium", "small"), ("large", "small")):
    d = abs(AX[a] - AX[b]); gap = d - GEAR_R[a] - GEAR_R[b]
    print(f"  {a}-{b}: centre distance {d * 1000:.2f} mm, outer radii {GEAR_R[a] * 1000:.0f}+{GEAR_R[b] * 1000:.0f} mm "
          f"-> tooth gap {gap * 1000:+.2f} mm {'OK' if gap > 0 else 'OVERLAP'}", flush=True)
    assert gap > 0, "gear teeth overlap: widen the axle spacing"
need = max(abs(AX["large"] - GEAR_R["large"]), abs(AX["small"] + GEAR_R["small"]))
print(f"  gears span x {(AX['large'] - GEAR_R['large']) * 1000:.2f} .. {(AX['small'] + GEAR_R['small']) * 1000:.2f} mm "
      f"(plate +-75 mm: {'fits' if need <= 0.075 else 'overhangs'})", flush=True)

stage = Usd.Stage.Open(SRC)
body = None
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        body = prim
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    P = np.array(mesh.GetPointsAttr().Get())
    sel = np.zeros(len(P), bool)
    for x in FACTORY_AXLES:
        sel |= (np.hypot(P[:, 0] - x, P[:, 1]) < R_SEL) & (P[:, 2] > PLATE_TOP + 1e-4)
    P[sel, 2] = PLATE_TOP
    if args.plate_half_x is not None:  # stretch the plate ends (points within 3 mm of an end move with it)
        hx = np.abs(P[:, 0]).max(); end = np.abs(P[:, 0]) > hx - 0.003
        P[end, 0] += np.sign(P[end, 0]) * (args.plate_half_x - hx)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    ext = np.r_[P.min(0), P.max(0)].reshape(2, 3)
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(ext.astype(np.float32)))
    print(f"{prim.GetPath()}: flattened {sel.sum()} axle points; plate x {P[:, 0].min() * 1000:.1f}..{P[:, 0].max() * 1000:.1f} "
          f"y {P[:, 1].min() * 1000:.1f}..{P[:, 1].max() * 1000:.1f} mm; max z now {P[:, 2].max():.4f}", flush=True)

# --- three new axles: cylinder r axle_r from the plate top to top - chamfer_h, cone frustum to tip_r at top
rings = [(PLATE_TOP, args.axle_r), (args.top - args.chamfer_h, args.axle_r), (args.top, args.tip_r)]
a = np.linspace(0, 2 * np.pi, N_SEG, endpoint=False)
for name, ax_x in AX.items():
    pts = [[ax_x + r * np.cos(t), r * np.sin(t), z] for z, r in rings for t in a]
    c_bot, c_top = len(pts), len(pts) + 1
    pts += [[ax_x, 0.0, PLATE_TOP], [ax_x, 0.0, args.top]]
    faces = []
    for k in range(len(rings) - 1):
        for j in range(N_SEG):
            i0, i1 = k * N_SEG + j, k * N_SEG + (j + 1) % N_SEG
            faces.append([i0, i1, i1 + N_SEG, i0 + N_SEG])
    top0 = (len(rings) - 1) * N_SEG
    for j in range(N_SEG):
        faces.append([c_bot, (j + 1) % N_SEG, j])
        faces.append([c_top, top0 + j, top0 + (j + 1) % N_SEG])
    axle = UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild(f"axle_{name}"))
    axle.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    axle.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
    axle.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
    P = np.array(pts)
    axle.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.r_[P.min(0), P.max(0)].reshape(2, 3).astype(np.float32)))
    UsdPhysics.CollisionAPI.Apply(axle.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(axle.GetPrim()).CreateApproximationAttr().Set("convexHull")
    print(f"axle_{name}: x {ax_x * 1000:.2f} mm, r {args.axle_r * 1000:.2f} mm (gear bore r 5.00 -> radial clearance "
          f"{5.0 - args.axle_r * 1000:.2f} mm), cone {args.chamfer_h * 1000:.1f} mm to tip r {args.tip_r * 1000:.2f} mm, top z {args.top}",
          flush=True)
stage.Export(os.path.abspath(OUT))
print("WROTE", os.path.abspath(OUT), flush=True)
os._exit(0)  # app.close() hangs in this setup
