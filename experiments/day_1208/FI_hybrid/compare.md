### small hybrid: insertion model_17500 fitted to the S-grasp carry vs model_14750

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | insertion model_17500 | current chain |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **47.3 %** (52.7 / 47.3 / 45.7 / 42.6 / 48.0) | **43.5 %** (49.6 / 43.4 / 40.6 / 37.9 / 46.1) |
| hand-off reached | 88.6 % | 88.7 % |
| seated, in-hand 0–15° at the hand-off | 90.3 % (n 257) | 83.7 % (n 263) |
| seated, in-hand 15–30° at the hand-off | 83.7 % (n 190) | 75.8 % (n 186) |
| seated, in-hand 30–60° at the hand-off | 54.1 % (n 290) | 50.7 % (n 292) |
| seated, in-hand 60–° at the hand-off | 14.4 % (n 397) | 12.2 % (n 394) |
| drop termination | 14.1 % | 13.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 253 / 377 | 252 / 377 |
| time to seat p50 / p90 (s, from the episode start) | 5.28 / 8.25 | 5.30 / 8.30 |
| cuRobo plan failures (% of planned) | 6.1 % (69 / 1133) | 6.3 % (72 / 1134) |
| plan failures, in-hand 0–15° | 6.6 % (17 / 257) | 6.8 % (18 / 263) |
| plan failures, in-hand 15–30° | 5.3 % (10 / 190) | 4.8 % (9 / 186) |
| plan failures, in-hand 30–60° | 12.4 % (36 / 290) | 12.3 % (36 / 292) |
| plan failures, in-hand 60–° | 1.5 % (6 / 396) | 2.3 % (9 / 393) |
| cuRobo path completed (of handed off) | 91.4 % | 90.7 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 81.5 % | 80.7 % |
| insertion success from REACHED | 65.2 % | 60.6 % |

**insertion model_17500** plan failures by reason: goal collision 35 (51 % of failures, 3.1 % of planned), path (trajopt) 14 (20 % of failures, 1.2 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 8 (12 % of failures, 0.7 % of planned)

**current chain** plan failures by reason: goal collision 32 (44 % of failures, 2.8 % of planned), path (trajopt) 18 (25 % of failures, 1.6 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 10 (14 % of failures, 0.9 % of planned)

Sources: insertion model_17500 = `experiments/day_1208/FI_hybrid/e2e/i17500_s*.pt`; current chain = `experiments/day_1207/S_grasp/e2e/hybrid_c9000_s*.pt`
