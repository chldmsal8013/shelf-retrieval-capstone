"""Build the cuRobo robot config (collision spheres + self-collision matrix) for the UR5 + 2F-85 URDF from usd_to_urdf.py.

The Isaac venv's websockets is too old for viser (cuRobo's viewer, imported by robot_builder at import time); a stub
module stands in for it, since nothing here visualises (no package change in the shared venv)."""
import sys, types, os
class _Stub(types.ModuleType):  # any attribute -> a placeholder class (type hints / base classes only)
    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return object
for m in ("viser", "viser.transforms", "viser.extras"):
    sys.modules[m] = _Stub(m)
import torch, numpy as np
from curobo.robot_builder import RobotBuilder

D = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(42); np.random.seed(42)
b = RobotBuilder(urdf_path=os.path.join(D, "ur5_robotiq_2f85.urdf"), asset_path=D, tool_frames=["ee_point"])
b.fit_collision_spheres(sphere_density=1.0, compute_metrics=True, clip_links={"base_link": ("z", 0.0)})
print("spheres", b.num_spheres, "links", b.collision_link_names, flush=True)
for n, m in (b.link_metrics or {}).items():
    print(f"  {n:22s} n {m.num_spheres:3d} cover {m.coverage * 100:5.1f}% protr {m.protrusion * 100:5.1f}% prot {m.protrusion_dist_mean * 1000:5.2f} mm")
b.compute_collision_matrix(prune_collisions=True, num_samples=2000)
cfg = b.build()
b.save(cfg, os.path.join(D, "ur5_robotiq_2f85.yml"))
print("saved", os.path.join(D, "ur5_robotiq_2f85.yml"), flush=True)
