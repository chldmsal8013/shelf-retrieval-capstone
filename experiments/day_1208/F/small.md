### small

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **45.8 %** (50.0 / 48.8 / 41.0 / 43.0 / 46.1) | **47.3 %** (52.7 / 47.3 / 45.7 / 42.6 / 48.0) |
| hand-off reached | 73.2 % | 88.6 % |
| seated, in-hand 0–15° at the hand-off | 94.4 % (n 252) | 90.3 % (n 257) |
| seated, in-hand 15–30° at the hand-off | 88.9 % (n 189) | 83.7 % (n 190) |
| seated, in-hand 30–60° at the hand-off | 57.7 % (n 189) | 54.1 % (n 290) |
| seated, in-hand 60–° at the hand-off | 23.1 % (n 307) | 14.4 % (n 397) |
| drop termination | 16.6 % | 14.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 8833 / 15976 | 253 / 377 |
| time to seat p50 / p90 (s, from the episode start) | 5.38 / 8.05 | 5.28 / 8.25 |
| cuRobo plan failures (% of planned) | – | 6.1 % (69 / 1133) |
| plan failures, in-hand 0–15° | – | 6.6 % (17 / 257) |
| plan failures, in-hand 15–30° | – | 5.3 % (10 / 190) |
| plan failures, in-hand 30–60° | – | 12.4 % (36 / 290) |
| plan failures, in-hand 60–° | – | 1.5 % (6 / 396) |
| cuRobo path completed (of handed off) | – | 91.4 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 81.5 % |
| insertion success from REACHED | – | 65.2 % |

**hybrid** plan failures by reason: goal collision 35 (51 % of failures, 3.1 % of planned), path (trajopt) 14 (20 % of failures, 1.2 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 8 (12 % of failures, 0.7 % of planned)

Sources: all-RL = `experiments/day_1208/R_small/e2e/r18800_s*.pt`; hybrid = `experiments/day_1208/FI_hybrid/e2e/i17500_s*.pt`
