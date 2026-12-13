### Recorded lift states lift_all.pt (n 748)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 241 | 92.5 | 0 / 3 / 2 / 7 / 0 / 6 | 0.07 / 0.09 | 2.98 / 2.98 | 9.07 | 1.18 | 94.6 | 4 / 12 | 190 |
| 15–30° | 229 | 86.9 | 0 / 2 / 1 / 15 / 0 / 12 | 0.07 / 0.09 | 2.98 / 2.98 | 9.39 | 1.19 | 87.9 | 4 / 10 | 190 |
| 30–60° | 178 | 72.5 | 0 / 2 / 2 / 27 / 0 / 18 | 0.07 / 0.13 | 2.98 / 2.98 | 9.80 | 1.17 | 77.5 | 4 / 9 | 95 |
| 60°+ | 100 | 76.0 | 0 / 0 / 0 / 9 / 0 / 15 | 0.07 / 0.14 | 2.58 / 2.98 | 10.36 | 1.03 | 6.6 | 5 / 9 | 95 |
| **all** | 748 | 83.8 | 0 / 7 / 5 / 58 / 0 / 51 | 0.07 / 0.09 | 2.98 / 2.98 | 9.35 | 1.18 | 78.3 | 4 / 10 | 122 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 51, gear-gear_base_3axle 4, robot-gear_base_3axle 2, robot-shelf2b_wall_xpos 1

Planned paths: closest box for the robot {'shelf_left_wall': 553, 'shelf_ceiling': 62, 'shelf2b_wall_xpos': 7}, for the gear {'shelf_left_wall': 500, 'shelf_ceiling': 91, 'shelf_back_wall': 32}; robot clearance < 3 mm in 1.4 %, gear < 3 mm in 0.8 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
