### v2 large floor True yaw True esc False: lift_all.pt (n 748)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 241 | 96.3 | 0 / 2 / 0 / 5 / 0 / 2 | 0.19 / 0.26 | 2.98 / 2.98 | 9.22 | 1.17 | 90.5 | 4 / 11 | 190 |
| 15–30° | 229 | 92.6 | 0 / 0 / 0 / 14 / 0 / 3 | 0.19 / 0.28 | 2.98 / 2.98 | 9.52 | 1.19 | 88.7 | 4 / 10 | 190 |
| 30–60° | 178 | 84.3 | 0 / 2 / 0 / 13 / 0 / 7 | 0.19 / 0.37 | 2.98 / 2.98 | 9.96 | 1.16 | 78.7 | 4 / 9 | 95 |
| 60°+ | 100 | 92.0 | 0 / 0 / 0 / 0 / 0 / 8 | 0.19 / 0.56 | 2.58 / 2.98 | 10.28 | 1.07 | 12.0 | 5 / 8 | 95 |
| **all** | 748 | 91.7 | 0 / 4 / 0 / 32 / 0 / 20 | 0.19 / 0.30 | 2.98 / 2.98 | 9.51 | 1.17 | 76.8 | 4 / 9 | 99 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 32

Planned paths: closest box for the robot {'shelf_left_wall': 618, 'shelf_ceiling': 59, 'shelf_back_wall': 4}, for the gear {'shelf_left_wall': 547, 'shelf_ceiling': 81, 'shelf_back_wall': 40}; robot clearance < 3 mm in 1.3 %, gear < 3 mm in 1.3 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
