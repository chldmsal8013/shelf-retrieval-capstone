### small hybrid: insertion model_18500 fitted to the S-grasp carry vs model_17500

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | insertion model_18500 | current chain |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.4 %** (55.1 / 57.8 / 49.6 / 50.0 / 54.3) | **47.3 %** (52.7 / 47.3 / 45.7 / 42.6 / 48.0) |
| hand-off reached | 92.6 % | 88.6 % |
| seated, in-hand 0–15° at the hand-off | 87.9 % (n 348) | 90.3 % (n 257) |
| seated, in-hand 15–30° at the hand-off | 82.9 % (n 175) | 83.7 % (n 190) |
| seated, in-hand 30–60° at the hand-off | 56.3 % (n 318) | 54.1 % (n 290) |
| seated, in-hand 60–° at the hand-off | 15.4 % (n 344) | 14.4 % (n 397) |
| drop termination | 10.7 % | 14.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 356 / 618 | 253 / 377 |
| time to seat p50 / p90 (s, from the episode start) | 5.28 / 8.22 | 5.28 / 8.25 |
| cuRobo plan failures (% of planned) | 6.5 % (76 / 1178) | 6.1 % (69 / 1133) |
| plan failures, in-hand 0–15° | 6.5 % (22 / 341) | 6.6 % (17 / 257) |
| plan failures, in-hand 15–30° | 9.1 % (16 / 175) | 5.3 % (10 / 190) |
| plan failures, in-hand 30–60° | 10.4 % (33 / 318) | 12.4 % (36 / 290) |
| plan failures, in-hand 60–° | 1.5 % (5 / 344) | 1.5 % (6 / 396) |
| cuRobo path completed (of handed off) | 91.6 % | 91.4 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 84.1 % | 81.5 % |
| insertion success from REACHED | 68.3 % | 65.2 % |

**insertion model_18500** plan failures by reason: goal collision 29 (38 % of failures, 2.5 % of planned), path (trajopt) 19 (25 % of failures, 1.6 % of planned), IK impossible 18 (24 % of failures, 1.5 % of planned), goal floor margin 10 (13 % of failures, 0.8 % of planned)

**current chain** plan failures by reason: goal collision 35 (51 % of failures, 3.1 % of planned), path (trajopt) 14 (20 % of failures, 1.2 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 8 (12 % of failures, 0.7 % of planned)

Sources: insertion model_18500 = `experiments/day_1211/FI2_hybrid/e2e/i18500_s*.pt`; current chain = `experiments/day_1208/FI_hybrid/e2e/i17500_s*.pt`
