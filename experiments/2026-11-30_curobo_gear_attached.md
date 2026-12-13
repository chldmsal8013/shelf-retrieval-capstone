# cuRobo path with the large gear held (11-30)

**Result first:** cuRobo plans the carry leg with a closed gripper and the large gear attached (0.10 s). In Isaac Lab the gear, physically gripped, follows the path without slipping (in-hand angle 1.7° throughout), and nothing comes within 3 mm of the shelves or the 3-axle base. Closest: gear–base 42 mm, gripper–base 26 mm.

## What was built (all new, `scripts/curobo/`; nothing in `experiments/curobo_prep/` or the envs changed)

1. `grip_probe.py` (Isaac):
   - Start pose by IK: EE (0.42, 0, 0.45), gripper down, so the gear is lifted out of the shelf-1 opening (x < 0.55).
   - The large gear is put upright in the open hand and the gripper closes on it.
   - Measured after 60 free steps: finger_joint 0.262 rad, gear root 14.6 mm below the EE point, in-hand 1.7°, held.
   - Saves the closed finger link poses and the gear render mesh (`out/gear_large.obj`: r 31.0 mm, z 5–30 mm above the root).
2. `build_closed.py`:
   - URDF copy with the 2F-85 fixed joints set to the measured closed poses (finger links rotated about 15°).
   - Collision spheres refit with the same RobotBuilder settings (88 spheres).
   - Adds an `attached_object` link on `ee_point`, with 48 sphere slots and no self-collision against the gripper links.
3. `plan_attached.py`:
   - Same scene boxes and planner as `plan_check.py`.
   - The gear is attached as 22 explicit spheres from the USD size (2 layers × (centre + 10 rim spheres), reaching 32 mm, z 0.5–34.5 mm), at the measured in-hand pose.
   - MorphIt on the gear mesh gave only 5–6 spheres that did not span the gear height, so it was not used.
4. `replay_attached.py` (Isaac):
   - Same grip, then the planned joint path is sent as the arm targets at 50 Hz (PD, no teleport), at plan speed and at 0.5×.
   - Distances are render-mesh points to the shelf boxes and the base AABB (`shelf_monitor.py`).

## Planning

| path | plan time | waypoints / duration | joint path | EE path | EE z range | closest (sphere model) |
|---|---|---|---|---|---|---|
| **gear attached**, lifted-out start → pre-insert | 0.10 s | 61 / 1.53 s | 3.02 rad | 0.89 m | 0.40–0.45 m | gear–base 37.7 mm, robot–base 26.0 mm |
| same start, closed gripper, no gear | 1.11 s (first call) | 61 / 1.53 s | 3.02 rad | 0.89 m | 0.40–0.45 m | robot–base 26.0 mm |
| 11-28 empty hand, pre-grasp (in shelf 1) → pre-insert | 0.08 s | 61 / 1.53 s | 3.05 rad | 1.12 m | 0.30–0.50 m | robot–shelf 1 left wall 16.4 mm |

- **The gear does not change the path.** The gear-attached and no-gear plans are identical (max joint difference 5e-6 rad). From a start already outside shelf 1, the path never brings the gear close to anything, so the gear cost is never active.
- **The 11-28 path differs because of its start, not the gear.** It starts inside shelf 1, so it first backs out past the left wall (16 mm) and travels 25 % farther.
- **Control (does cuRobo really see the gear?):**
  - A 10 × 10 × 16 mm probe box was placed on the gear rim, 25 mm from every robot sphere.
  - With the gear attached the plan is refused; without it the plan succeeds.

## Isaac replay (gear physically held)

| speed | path time | gear lost | gear–EE (start → end) | in-hand max | joint tracking err max | closest (render mesh) |
|---|---|---|---|---|---|---|
| plan (1.0×) | 1.5 s | no | 14.6 → 14.7 mm | 1.71° | 0.27 rad | gear–base 42.4, gripper–base 26.4, arm–shelf 2 side wall 101 mm |
| 0.5× | 3.0 s | no | 14.7 → 14.7 mm | 1.72° | 0.14 rad | gear–base 42.6, gripper–base 26.7, arm 105 mm |

- The gear's tilt from vertical reaches 2.7° at the end. That is the pre-insert goal orientation (taken from the large-axle band pose); the in-hand angle is unchanged.

## Limits

- **Grip is idealised:** the gear is placed upright in the open hand by script, not picked by a policy. Real hand-offs carry 0–80° in-hand angles.
- **One start pose only:** chosen by IK, not taken from a model_8800 episode.
- **Simplified collision geometry:** the base is one bounding box (axles included), and the gear collision model is spheres over its USD size.
- **Distances, not contact events:** PhysX contact events are not delivered in this GPU setup (see `final_videos/1130_ppt/README.md`).
- **Not demonstrated:** the final descent onto the axle (pre-insert → insert) was not planned.

## Files

- `scripts/curobo/`: the scripts above and their logs (`out_*.log`).
- `scripts/curobo/out/`: `grip_probe.json`, `gear_large.obj`, `ur5_robotiq_2f85_closed_large.{urdf,yml}`, `plan_attached.json`, `replay_attached.json`, `replay_log_speed*.npy`, `replay_raw_speed1.0.mp4`.
- Video: `final_videos/1130_ppt/c7_curobo_path_with_large_gear.mp4`.
