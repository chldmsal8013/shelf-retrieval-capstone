"""Make a copy of a Factory gear (large, medium or small) whose origin is on the gear's axis (xy only).

The Factory gear origins sit on the base origin, not on the gear: the gear centre is at x -30.25 mm (large) /
+20.25 mm (medium) / +50.75 mm (small) from its origin (Factory GearBase.<size>_gear_base_offset). Rewards and observations use the origin, so a policy aiming at it
pinches the gear's rim (experiments/2026-11-03_gearbase_large_assets.txt). This shifts the visual and the SDF
collision mesh by -offset in x so the origin is on the axis. z is unchanged (origin stays 17.5 mm below the bbox
centre, as for the medium gear), so rest/lift heights keep their meaning.

Usage: python scripts/make_gear_centered.py [--gear large|medium|small]
Output: source/shelf_retrieval/shelf_retrieval/assets/factory_gear_<gear>_centered.usd
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--gear", choices=["large", "medium", "small"], default="large")
args = parser.parse_args()
app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR  # noqa: E402
from pxr import Usd, UsdGeom, Vt  # noqa: E402

SRC = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_{args.gear}.usd"
OUT = os.path.join(os.path.dirname(__file__), "..", "source", "shelf_retrieval", "shelf_retrieval", "assets",
                   f"factory_gear_{args.gear}_centered.usd")
SHIFT_X = {"large": 0.03025, "medium": -0.02025, "small": -0.05075}[args.gear]  # = -GearBase.<gear>_gear_base_offset[0]

stage = Usd.Stage.Open(SRC)
for prim in stage.Traverse():
    attrs = {a.GetName(): a.Get() for a in prim.GetAttributes() if a.GetName().startswith("physics:centerOfMass")}
    if attrs:
        print(f"{prim.GetPath()}: {attrs}", flush=True)
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    P = np.array(mesh.GetPointsAttr().Get())
    P[:, 0] += SHIFT_X
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    ext = np.r_[P.min(0), P.max(0)].reshape(2, 3)
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(ext.astype(np.float32)))
    c = (P.min(0) + P.max(0)) / 2
    print(f"{prim.GetPath()}: shifted {len(P)} points; bbox centre now {np.round(c * 1000, 2)} mm", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
stage.Export(OUT)
print("WROTE", os.path.abspath(OUT), flush=True)
os._exit(0)  # app.close() hangs in this setup
