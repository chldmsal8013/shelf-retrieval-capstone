### End to end, 256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | hybrid, fine-tuned insertion (model_9200) | hybrid, model_5700 | all-RL (model_8800 → V3 → model_5700) |
|---|---|---|---|
| **seated, 5-seed mean** | **52.3 %** (52.3 / 57.8 / 48.8 / 50.4 / 52.0) | **40.9 %** (40.2 / 45.3 / 40.2 / 41.4 / 37.5) | **45.0 %** (44.1 / 51.2 / 43.4 / 41.4 / 44.9) |
| hand-off reached | 96.6 % | 96.1 % | 86.0 % |
| seated, in-hand 0–15° | 77.7 % (n 400) | 73.9 % (n 402) | 82.8 % (n 378) |
| seated, in-hand 15–30° | 71.3 % (n 373) | 46.4 % (n 371) | 58.8 % (n 335) |
| seated, in-hand 30–60° | 25.6 % (n 316) | 16.0 % (n 306) | 21.7 % (n 254) |
| seated, in-hand 60–° | 7.5 % (n 147) | 4.0 % (n 151) | 8.2 % (n 134) |
| cuRobo path completed (of handed off) | 80.1 % | 80.0 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 74.3 % | 73.8 % | – |
| **insertion success from REACHED states** | **72.4 %** | **57.6 %** | – |
| insertion success from any held path end | 72.0 % | 57.0 % | – |
| drop termination | 5.2 % | 5.4 % | 12.1 % |

### cuRobo plan failures, 5 seeds: 234 of 1229 planned (19.0 %)

| reason | count | % of failures | % of planned |
|---|---|---|---|
| goal collision | 112 | 47.9 | 9.1 |
| path (trajopt) | 101 | 43.2 | 8.2 |
| IK impossible | 16 | 6.8 | 1.3 |
| joint range (goal) | 5 | 2.1 | 0.4 |

| in-hand at the hand-off | planned | failed % | by reason |
|---|---|---|---|
| 0–15° | 402 | 7.5 | {'IK impossible': 7, 'goal collision': 10, 'path (trajopt)': 12, 'joint range (goal)': 1} |
| 15–30° | 371 | 10.8 | {'path (trajopt)': 18, 'IK impossible': 3, 'goal collision': 17, 'joint range (goal)': 2} |
| 30–60° | 305 | 38.4 | {'goal collision': 67, 'path (trajopt)': 44, 'joint range (goal)': 2, 'IK impossible': 4} |
| 60–° | 151 | 31.1 | {'goal collision': 18, 'path (trajopt)': 27, 'IK impossible': 2} |

Goal collision (closest object at the scene-free IK solution): {'robot-gear_base_3axle': 6, 'gear-gear_base_3axle': 6, 'robot-shelf2b_floor': 97, 'robot-shelf2b_wall_xpos': 3}
Path failures: escape distance p10/50/90 [18.5, 20.2, 39.8] mm (successes [18.4, 36.7, 38.7] mm); start clearance [-13.8, -10.7, -2.8] mm
