### Proxy lift states (daytime dry run): 400 of 400 grasp geometries from model_8800 hand-off records, synthetic arm pose

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 144 | 95.1 | 0 / 1 / 0 / 6 / 0 / 0 | 0.14 / 0.20 | 2.82 / 3.22 | 9.62 | 1.14 | 94.2 | 6 / 11 | 63 |
| 15–30° | 110 | 90.0 | 0 / 1 / 0 / 8 / 0 / 2 | 0.14 / 0.18 | 2.82 / 3.22 | 10.16 | 1.15 | 91.9 | 6 / 13 | 62 |
| 30–60° | 97 | 79.4 | 0 / 0 / 0 / 19 / 0 / 1 | 0.14 / 0.20 | 2.82 / 3.22 | 10.54 | 1.11 | 79.2 | 7 / 11 | 61 |
| 60°+ | 49 | 81.6 | 0 / 0 / 0 / 5 / 0 / 4 | 0.12 / 0.18 | 2.82 / 3.22 | 10.89 | 1.10 | 5.0 | 8 / 8 | 63 |
| **all** | 400 | 88.2 | 0 / 2 / 0 / 38 / 0 / 7 | 0.14 / 0.19 | 2.82 / 3.22 | 10.06 | 1.13 | 80.2 | 6 / 10 | 62 |

Goal collision (IK solution found without the scene; closest object at that solution): robot-shelf2b_floor 33, robot-gear_base_3axle 5

Planned paths: closest box for the robot {'shelf_left_wall': 334, 'shelf2b_wall_xpos': 7, 'shelf_floor': 5}, for the gear {'shelf_left_wall': 274, 'shelf_floor': 79}; robot clearance < 3 mm in 0.0 %, gear < 3 mm in 0.6 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
