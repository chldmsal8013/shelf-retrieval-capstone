### v2 large floor True yaw True esc True: lift_all.pt (n 121)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 18 | 55.6 | 0 / 2 / 0 / 5 / 0 / 1 | 0.18 / 0.59 | 2.98 / 3.11 | 8.98 | 1.17 | 40.0 | 7 / 9 | 190 |
| 15–30° | 30 | 46.7 | 0 / 0 / 0 / 13 / 0 / 2 | 0.15 / 0.23 | 2.98 / 3.01 | 9.54 | 1.19 | 78.6 | 9 / 10 | 190 |
| 30–60° | 49 | 59.2 | 0 / 1 / 0 / 11 / 0 / 4 | 0.18 / 0.58 | 2.98 / 3.00 | 9.97 | 1.17 | 62.1 | 8 / 10 | 190 |
| 60°+ | 24 | 100.0 | 0 / 0 / 0 / 0 / 0 / 0 | 0.20 / 1.04 | 2.58 / 3.01 | 10.36 | 1.12 | 8.3 | 8 / 8 | 187 |
| **all** | 121 | 63.6 | 0 / 3 / 0 / 29 / 0 / 7 | 0.19 / 0.55 | 2.98 / 3.02 | 9.84 | 1.17 | 45.5 | 8 / 9 | 190 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 29

Planned paths: closest box for the robot {'shelf_left_wall': 56, 'shelf_ceiling': 20, 'shelf2b_wall_xpos': 1}, for the gear {'shelf_left_wall': 61, 'shelf_ceiling': 11, 'shelf_back_wall': 3}; robot clearance < 3 mm in 1.3 %, gear < 3 mm in 0.0 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
