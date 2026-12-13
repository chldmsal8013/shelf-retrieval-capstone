# cuRobo setup: UR5 + Robotiq 2F-85 among the shelves (11-28, planning check only)

Files: `curobo_prep/`
- `usd_to_urdf.py`: URDF and meshes from the sim USD.
- `ur5_robotiq_2f85.urdf`, `meshes/`.
- `build_robot.py`: collision spheres and self-collision matrix; writes `ur5_robotiq_2f85.yml`.
- `scene_boxes.json`.
- `plan_check.py`, `plan_check.out`, `plan_check.json`.

## Result

cuRobo plans every requested path, with shelf 1, shelf 2, the 3-axle base and the ground as obstacles. **All 9 plans succeeded.**

| plan | result | planning time | trajectory |
|---|---|---|---|
| pre-grasp over the gear (spawn centre) → home (joint goal) | OK | 1.9 s (first call) | 1.0 s |
| home → pre-insert over the large axle (pose goal) | OK | 0.09 s | 1.0 s |
| pre-insert → home | OK | 0.23 s | 1.0 s |
| home → pre-grasp, gear at (0.75, 0) | OK | 0.13 s | 1.0 s |
| home → pre-grasp, gear at (0.78, ±0.10) | OK / OK | 0.10–0.11 s | 1.5 s |
| home → pre-grasp, gear at (0.72, ±0.10) | OK / OK | 0.11–0.19 s | 1.0–1.5 s |
| pre-grasp (centre) → pre-insert directly | OK | 0.08 s | 1.5 s |

- **Kinematics match the simulation.**
  - At the env's reset pose, cuRobo puts the EE point at (0.7499, 0.0000, 0.3002) with the gripper pointing straight down. The sim has (0.75, 0, 0.30).
  - At the large-axle release-band pose it gives EE (−0.0556, 0.6194, 0.3484), pointing down. The sim has the gear root at (−0.0555, 0.62, ~0.335), and the EE point is 13 mm above the root.
- **Poses used:**
  - **Pre-grasp:** EE 10 cm above the gear root, pointing down, at the reset yaw. This is the vertical grasp checked in the shelf diagnosis. It was tested at the spawn centre and the 4 corners of the spawn range (x ±3 cm, y ±10 cm).
  - **Pre-insert:** the large 3-axle env's arm offset (the upright pose with the gear on the large axle), raised 5 cm.
  - **Home (my choice):** `[0.785, -1.571, 1.571, -1.571, -1.571, 0]`, folded between the two shelves (shoulder pan 45°), EE at (0.27, 0.42, 0.30).
- **The planner reaches pre-insert with wrist 3 at −0.452 rad,** where the sim's arm offset uses 5.831 rad. That is the same angle (5.831 − 2π). Before executing in the sim, check it against the wrist-3 limits there, or plan in joint space to the sim's value.

## What I built

1. **URDF from the simulation USD** (`/home/choi/ur5_robotiq_2f85.usd`), not from a stock UR5 URDF, so the kinematics match the sim exactly.
   - Joint origins come from the authored link poses; axes come from the USD joint axes.
   - 16 links with render meshes as OBJ, in the link frame.
   - The 2F-85 joints are **fixed in the open pose** (finger 0), the widest envelope.
   - The Robotiq `base_link` is renamed `gripper_base`.
   - Added an `ee_point` link = wrist_3 + 13 cm, the same as the env's EE frame.
2. **Collision spheres and self-collision matrix** from cuRobo `RobotBuilder` (MorphIt fit, seed 42): 88 spheres on 16 links, and a self-collision ignore matrix from 2,000 samples.
   - The arm links cover 92–99 % of their meshes.
   - Thin gripper parts (outer fingers, inner knuckles) and the base plate get low "coverage" numbers because their meshes are thin shells, but they are still covered by surface spheres.
3. **World:** axis-aligned cuboids in the robot base frame (= env frame):
   - shelf 1: floor, ceiling, side and back walls, upper storey;
   - shelf 2: floor, ceiling, side and back walls;
   - the 3-axle base bounding box, x −0.095..0.055, y 0.583..0.658, z 0.30..0.345;
   - a ground slab below z 0.

## What is needed / not done

- **Kernel backend.** The installed cuRobo (0.8, `~/IsaacLab/curobo`) had no GPU kernel backend: `nvcc` isn't installed and `cuda-core` wasn't installed.
  - I installed `cuda-core 1.3.1`, `cuda-bindings 12.9` and `cuda-pathfinder` into **`~/curobo_pydeps`** (`pip install --target ... --no-deps`). Use it with `PYTHONPATH=~/curobo_pydeps`.
  - The shared Isaac venv is unchanged, so training and evals are unaffected.
  - Setting it up properly means adding `cuda-core[cu12]` to the venv, or building with `CUROBO_USE_PYBIND=1` (needs nvcc).
- **Viewer.** cuRobo's `RobotBuilder` imports the viser viewer, which fails with the venv's old `websockets`. My scripts register a stub module, since nothing is visualised. Viewing the spheres needs a newer `websockets` / `viser`, best in a separate venv.
- **Standalone clearance check.** `RobotCollisionChecker.load_from_config` failed with `KeyError('robot_cfg')` on my YAML, so I have no independent clearance numbers along the paths. The planner's own collision costs did apply, at an activation distance of 1 cm.
- **Not modelled yet:**
  - the **held gear** in the hand for the pre-insert legs; it should be attached through the planner's `attachment_manager`;
  - the gripper's closed shape;
  - the final descent / insertion and the grasp approach (`plan_grasp`).
- **Not done:** executing the plans in Isaac Sim (only a planning check was asked for).

## Choices I made

- **Gripper fixed open:** it is a superset of the closed shape for clearance. Closing changes only the finger links.
- **Home pose:** chosen by me (the env has no "home"; its reset pose is the pre-grasp inside shelf 1). It is the first candidate that the planner accepted as start and goal.
- **Shelf geometry** is taken from the CarryFix scene (the same boxes as the shelf diagnosis). The single-axle peg base is replaced by the 3-axle base, as asked.
- **GPU use:** cuRobo setup and planning used under 2 GB for a few minutes. I ran it alongside the CarryFix2 training because it does not load the GPU noticeably.
