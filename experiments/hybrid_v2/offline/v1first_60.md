### v2 large floor True yaw True esc True: lift_all.pt (n 60)

| in-hand at the hand-off | n | plan success % | failures: joint range (start) / IK impossible / joint range (goal) / goal collision / start collision / path | plan time p50 / p90 s | path duration p50 / p90 s | joint path p50 rad | EE path p50 m | goal in model_5700 core box % | min clearance robot / gear p10 mm | max jerk p50 rad/s³ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–15° | 19 | 94.7 | 0 / 0 / 0 / 0 / 0 / 1 | 0.18 / 0.27 | 2.98 / 2.98 | 9.01 | 1.21 | 94.4 | 9 / 14 | 190 |
| 15–30° | 22 | 90.9 | 0 / 2 / 0 / 0 / 0 / 0 | 0.22 / 0.29 | 2.98 / 2.98 | 9.37 | 1.18 | 85.0 | 9 / 11 | 190 |
| 30–60° | 13 | 100.0 | 0 / 0 / 0 / 0 / 0 / 0 | 0.21 / 0.27 | 2.98 / 2.98 | 9.84 | 1.13 | 69.2 | 9 / 10 | 190 |
| 60°+ | 6 | 100.0 | 0 / 0 / 0 / 0 / 0 / 0 | 0.15 / 0.36 | 2.62 / 2.99 | 10.14 | 1.06 | 16.7 | 8 / 8 | 184 |
| **all** | 60 | 95.0 | 0 / 2 / 0 / 0 / 0 / 1 | 0.19 / 0.30 | 2.98 / 2.98 | 9.38 | 1.18 | 77.2 | 9 / 10 | 190 |

Planned paths: closest box for the robot {'shelf_left_wall': 50, 'shelf_ceiling': 7}, for the gear {'shelf_left_wall': 46, 'shelf_ceiling': 7, 'shelf_back_wall': 4}; robot clearance < 3 mm in 0.0 %, gear < 3 mm in 0.0 % (sphere model); gear at the path end: xy p90 0.0 mm, tilt p90 0.0°
