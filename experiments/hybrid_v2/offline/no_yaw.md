### v2 large floor True yaw False esc True: lift_all.pt (n 748)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 241 | 94.2 | 0 / 4 / 2 / 8 / 0 / 0 | 0.15 / 0.21 | 2.98 / 2.98 | 9.09 | 1.18 | 93.4 | 9 / 13 | 190 |
| 15–30° | 229 | 89.5 | 0 / 1 / 1 / 21 / 0 / 1 | 0.15 / 0.22 | 2.98 / 2.98 | 9.36 | 1.19 | 88.8 | 9 / 11 | 190 |
| 30–60° | 178 | 78.1 | 0 / 2 / 2 / 30 / 0 / 2 | 0.14 / 0.53 | 2.98 / 3.02 | 9.85 | 1.17 | 81.3 | 9 / 10 | 190 |
| 60°+ | 100 | 87.0 | 0 / 0 / 1 / 7 / 0 / 4 | 0.17 / 0.58 | 2.58 / 3.02 | 10.02 | 1.08 | 6.9 | 8 / 9 | 190 |
| **all** | 748 | 88.0 | 0 / 7 / 6 / 66 / 0 / 7 | 0.15 / 0.26 | 2.98 / 2.99 | 9.33 | 1.18 | 78.0 | 9 / 10 | 190 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 57, gear-gear_base_3axle 6, robot-gear_base_3axle 2, robot-shelf2b_wall_xpos 1

Planned paths: closest box for the robot {'shelf_left_wall': 556, 'shelf_ceiling': 90, 'shelf2b_wall_xpos': 12}, for the gear {'shelf_left_wall': 527, 'shelf_ceiling': 102, 'shelf_back_wall': 17}; robot clearance < 3 mm in 0.2 %, gear < 3 mm in 0.0 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
