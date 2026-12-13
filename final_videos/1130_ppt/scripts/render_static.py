"""s07 static renders (no robot, no physics stepping of note: gears kinematic): 3-axle chamfer base with the 3 Factory gears seated,
front / top / oblique / tooth-gap close-up; original Factory large axle vs thin chamfered axle at the same camera angle.
Asset placement from joint_pos_env_cfg.py: 3-axle base axles at local x -0.03525 (large), +0.02025 (medium), +0.05575 (small)
(base at x -0.02025 puts them at -0.0555 / 0 / 0.0355); original large-only base yaw -90 puts its axle at base + (0, 0.03025)."""
import argparse, os, sys, math
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np, torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from PIL import Image
A = os.path.expanduser("~/shelf_retrieval/source/shelf_retrieval/shelf_retrieval/assets/")
OUT = os.path.expanduser("~/shelf_retrieval/final_videos/1130_ppt/raw/")
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cpu"))
gc = sim_utils.CuboidCfg(size=(6.0, 6.0, 0.01), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.90, 0.90, 0.90), roughness=0.8)); gc.func("/World/ground", gc, translation=(0.5, 0, -0.0055))
sim_utils.DomeLightCfg(color=(0.97, 0.97, 0.97), intensity=2500.0).func("/World/dome", sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=2500.0))
dl = sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0); dl.func("/World/sun", dl, orientation=(0.92, 0.2, 0.3, 0.0))
kin = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
def usd(path, prim, pos, yaw_deg=0.0, rigid=False):
    c = sim_utils.UsdFileCfg(usd_path=A + path, rigid_props=kin if rigid else None)
    h = math.radians(yaw_deg) / 2; c.func(prim, c, translation=pos, orientation=(math.cos(h), 0, 0, math.sin(h)))
BX = -0.02025  # 3-axle base, axles at x -0.0555 / 0 / 0.0355, y 0
usd("factory_gear_base_3axle_chamfer.usd", "/World/base3", (BX, 0.0, 0.0))
ZS = 0.0001  # seated gear root height above the base origin (0.3001 at base z 0.30)
usd("factory_gear_large_centered.usd", "/World/gL", (-0.0555, 0.0, ZS), 0, True)
usd("factory_gear_medium_centered.usd", "/World/gM", (0.0, 0.0, ZS), 0, True)
usd("factory_gear_small_centered.usd", "/World/gS", (0.0355, 0.0, ZS), 0, True)
# axle comparison: original large-only base (axle at (0.5, 0)) and a bare 3-axle base (large axle at (1.0, 0))
usd("factory_gear_base_large_only.usd", "/World/base_orig", (0.5, -0.03025, 0.0), -90)
usd("factory_gear_base_3axle_chamfer.usd", "/World/base3b", (1.0 + 0.03525, 0.0, 0.0))
cam = Camera(CameraCfg(prim_path="/World/cam", update_period=0, height=1080, width=1920, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.005, 20.0))))
sim.reset()
VIEWS = {  # name: (eye, target, focal length)
    "s07_3axle_front": ((-0.02, -0.42, 0.10), (-0.02, 0.0, 0.025), 30.0),
    "s07_3axle_top": ((-0.02, -0.0005, 0.42), (-0.02, 0.0, 0.0), 30.0),
    "s07_3axle_oblique": ((0.20, -0.30, 0.26), (-0.015, 0.0, 0.02), 30.0),
    "s07_3axle_tooth_gap_closeup": ((-0.0228, -0.0003, 0.11), (-0.0228, 0.0, 0.015), 50.0),
    "s07_axle_orig": ((0.5 + 0.09, -0.12, 0.075), (0.5, 0.0, 0.02), 35.0),
    "s07_axle_chamfer": ((1.0 + 0.09, -0.12, 0.075), (1.0, 0.0, 0.02), 35.0),
}
for name, (eye, tgt, fl) in VIEWS.items():
    cam._sensor_prims[0].GetFocalLengthAttr().Set(fl)
    cam.set_world_poses_from_view(torch.tensor([eye]), torch.tensor([tgt]))
    for _ in range(12): sim.render()
    cam.update(0.0); img = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
    Image.fromarray(img).save(OUT + name + ".png"); print("WROTE", name, flush=True)
sys.stdout.flush(); os._exit(0)
