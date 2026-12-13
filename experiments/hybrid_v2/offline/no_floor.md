### v2 large floor False yaw True esc True: lift_all.pt (n 748)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 241 | 96.3 | 0 / 1 / 0 / 5 / 0 / 3 | 0.20 / 0.28 | 2.98 / 2.98 | 9.23 | 1.18 | 91.8 | 9 / 13 | 190 |
| 15–30° | 229 | 93.4 | 0 / 1 / 0 / 14 / 0 / 0 | 0.18 / 0.27 | 2.98 / 2.98 | 9.53 | 1.19 | 88.3 | 9 / 10 | 190 |
| 30–60° | 178 | 88.8 | 0 / 2 / 0 / 14 / 0 / 4 | 0.20 / 0.49 | 2.98 / 3.00 | 10.11 | 1.18 | 77.2 | 9 / 9 | 190 |
| 60°+ | 100 | 100.0 | 0 / 0 / 0 / 0 / 0 / 0 | 0.20 / 0.45 | 2.58 / 3.02 | 10.41 | 1.08 | 12.0 | 8 / 8 | 190 |
| **all** | 748 | 94.1 | 0 / 4 / 0 / 33 / 0 / 7 | 0.20 / 0.35 | 2.98 / 2.98 | 9.52 | 1.18 | 76.1 | 9 / 10 | 190 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 32, robot-gear_base_3axle 1

Planned paths: closest box for the robot {'shelf_left_wall': 582, 'shelf_ceiling': 104, 'shelf2b_wall_xpos': 13}, for the gear {'shelf_left_wall': 565, 'shelf_ceiling': 107, 'shelf_back_wall': 18}; robot clearance < 3 mm in 0.3 %, gear < 3 mm in 0.0 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
