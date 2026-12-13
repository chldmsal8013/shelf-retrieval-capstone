### small

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **33.3 %** (34.0 / 33.6 / 31.6 / 33.2 / 34.0) | **43.5 %** (49.6 / 43.4 / 40.6 / 37.9 / 46.1) |
| hand-off reached | 73.5 % | 88.7 % |
| seated, in-hand 0–15° at the hand-off | 79.2 % (n 245) | 83.7 % (n 263) |
| seated, in-hand 15–30° at the hand-off | 52.1 % (n 188) | 75.8 % (n 186) |
| seated, in-hand 30–60° at the hand-off | 48.5 % (n 204) | 50.7 % (n 292) |
| seated, in-hand 60–° at the hand-off | 11.5 % (n 304) | 12.2 % (n 394) |
| drop termination | 25.1 % | 13.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 15776 / 27881 | 252 / 377 |
| time to seat p50 / p90 (s, from the episode start) | 5.60 / 8.88 | 5.30 / 8.30 |
| cuRobo plan failures (% of planned) | – | 6.3 % (72 / 1134) |
| plan failures, in-hand 0–15° | – | 6.8 % (18 / 263) |
| plan failures, in-hand 15–30° | – | 4.8 % (9 / 186) |
| plan failures, in-hand 30–60° | – | 12.3 % (36 / 292) |
| plan failures, in-hand 60–° | – | 2.3 % (9 / 393) |
| cuRobo path completed (of handed off) | – | 90.7 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 80.7 % |
| insertion success from REACHED | – | 60.6 % |

**hybrid** plan failures by reason: goal collision 32 (44 % of failures, 2.8 % of planned), path (trajopt) 18 (25 % of failures, 1.6 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 10 (14 % of failures, 0.9 % of planned)

Sources: all-RL = `experiments/day_1207/S_grasp/e2e/rlonly_c9000_s*.pt`; hybrid = `experiments/day_1207/S_grasp/e2e/hybrid_c9000_s*.pt`
