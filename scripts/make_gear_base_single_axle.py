"""Make a Factory gear base with only one axle (large or medium).

The Factory base (one mesh) carries three axles: large x -30.25 mm, medium +20.25 mm, small +50.75 mm (base frame).
With a gear on its axle, the open 2F-85 fingers land on the neighbouring empty axles and the hand stops high.
This flattens the other axles' vertices onto the plate top (z 0.005), in both the visual and the SDF collision
mesh, so the plate keeps its shape with no hole. Everything else is copied unchanged.

Usage: python scripts/make_gear_base_single_axle.py [--keep large|medium]
Output: source/shelf_retrieval/shelf_retrieval/assets/factory_gear_base_<keep>_only.usd
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--keep", choices=["large", "medium"], default="large")
args = parser.parse_args()
app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR  # noqa: E402
from pxr import Usd, UsdGeom, Vt  # noqa: E402

SRC = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_base.usd"
OUT = os.path.join(os.path.dirname(__file__), "..", "source", "shelf_retrieval", "shelf_retrieval", "assets",
                   f"factory_gear_base_{args.keep}_only.usd")
AXLES = {"large": -0.03025, "medium": 0.02025, "small": 0.05075}  # axle centres (y = 0)
REMOVE_X = tuple(x for k, x in AXLES.items() if k != args.keep)
PLATE_TOP, R = 0.005, 0.006  # axle radius 4.75 mm

stage = Usd.Stage.Open(SRC)
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    P = np.array(mesh.GetPointsAttr().Get())
    sel = np.zeros(len(P), bool)
    for ax in REMOVE_X:
        sel |= (np.hypot(P[:, 0] - ax, P[:, 1]) < R) & (P[:, 2] > PLATE_TOP + 1e-4)
    P[sel, 2] = PLATE_TOP
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    ext = np.r_[P.min(0), P.max(0)].reshape(2, 3)
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(ext.astype(np.float32)))
    above = P[P[:, 2] > PLATE_TOP + 1e-4]
    print(f"{prim.GetPath()}: flattened {sel.sum()} points; points above the plate now at x "
          f"{above[:, 0].min() * 1000:.2f}..{above[:, 0].max() * 1000:.2f} mm", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
stage.Export(OUT)
print("WROTE", os.path.abspath(OUT), flush=True)
os._exit(0)  # app.close() hangs in this setup
