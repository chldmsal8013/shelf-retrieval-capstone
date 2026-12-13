### v2 large floor True yaw True esc True: lift_all.pt (n 748)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 241 | 96.3 | 0 / 2 / 0 / 5 / 0 / 2 | 0.19 / 0.28 | 2.98 / 2.98 | 9.20 | 1.17 | 92.2 | 9 / 12 | 190 |
| 15–30° | 229 | 93.0 | 0 / 2 / 0 / 14 / 0 / 0 | 0.18 / 0.26 | 2.98 / 2.98 | 9.54 | 1.19 | 88.3 | 9 / 10 | 190 |
| 30–60° | 178 | 85.4 | 0 / 1 / 0 / 12 / 0 / 5 | 0.20 / 0.41 | 2.98 / 3.02 | 10.03 | 1.18 | 79.6 | 9 / 10 | 190 |
| 60°+ | 100 | 100.0 | 0 / 0 / 0 / 0 / 0 / 0 | 0.20 / 0.49 | 2.58 / 3.00 | 10.46 | 1.09 | 11.0 | 9 / 9 | 190 |
| **all** | 748 | 93.2 | 0 / 5 / 0 / 31 / 0 / 7 | 0.19 / 0.33 | 2.98 / 2.98 | 9.52 | 1.17 | 76.6 | 9 / 10 | 190 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 31

Planned paths: closest box for the robot {'shelf_left_wall': 592, 'shelf_ceiling': 98, 'shelf2b_wall_xpos': 4}, for the gear {'shelf_left_wall': 560, 'shelf_ceiling': 100, 'shelf_back_wall': 25}; robot clearance < 3 mm in 0.0 %, gear < 3 mm in 0.0 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
