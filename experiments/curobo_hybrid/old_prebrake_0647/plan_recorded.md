### Recorded lift states lift_all.pt (n 734)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 238 | 5.0 | 0 / 4 / 1 / 4 / 216 / 1 | 0.03 / 0.03 | 2.82 / 2.82 | 8.78 | 1.08 | 66.7 | 7 / 6 | 65 |
| 15–30° | 233 | 4.3 | 0 / 3 / 0 / 9 / 209 / 2 | 0.03 / 0.03 | 2.42 / 2.82 | 9.22 | 1.19 | 90.0 | 1 / 4 | 72 |
| 30–60° | 174 | 4.0 | 0 / 1 / 0 / 29 / 137 / 0 | 0.03 / 0.03 | 2.42 / 3.14 | 9.73 | 1.09 | 85.7 | 7 / 6 | 66 |
| 60°+ | 89 | 12.4 | 0 / 0 / 0 / 4 / 74 / 0 | 0.03 / 0.05 | 2.42 / 2.42 | 9.03 | 0.96 | 18.2 | 3 / 9 | 71 |
| **all** | 734 | 5.4 | 0 / 8 / 1 / 46 / 636 / 3 | 0.03 / 0.03 | 2.42 / 2.82 | 9.17 | 1.09 | 62.5 | 3 / 5 | 68 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 43, robot-gear_base_3axle 3

Planned paths: closest box for the robot {'shelf_left_wall': 33, 'shelf_ceiling': 4, 'shelf2b_wall_xpos': 2}, for the gear {'shelf_left_wall': 35, 'shelf_ceiling': 3, 'shelf2b_wall_xpos': 1}; robot clearance < 3 mm in 12.5 %, gear < 3 mm in 5.0 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
