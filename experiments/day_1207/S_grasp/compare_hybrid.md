### small hybrid: S-grasp carry model_9000 vs model_6500

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | S-grasp model_9000 | current (carry model_6500) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **43.5 %** (49.6 / 43.4 / 40.6 / 37.9 / 46.1) | **31.7 %** (31.2 / 35.9 / 31.6 / 28.5 / 31.2) |
| hand-off reached | 88.7 % | 83.6 % |
| seated, in-hand 0–15° at the hand-off | 83.7 % (n 263) | 70.9 % (n 189) |
| seated, in-hand 15–30° at the hand-off | 75.8 % (n 186) | 68.2 % (n 132) |
| seated, in-hand 30–60° at the hand-off | 50.7 % (n 292) | 38.9 % (n 314) |
| seated, in-hand 60–° at the hand-off | 12.2 % (n 394) | 13.8 % (n 435) |
| drop termination | 13.4 % | 15.2 % |
| middle segment jerk max p50 / p90 (rad/s³) | 252 / 377 | 246 / 436 |
| time to seat p50 / p90 (s, from the episode start) | 5.30 / 8.30 | 5.76 / 9.45 |
| cuRobo plan failures (% of planned) | 6.3 % (72 / 1134) | 11.1 % (118 / 1066) |
| plan failures, in-hand 0–15° | 6.8 % (18 / 263) | 19.0 % (36 / 189) |
| plan failures, in-hand 15–30° | 4.8 % (9 / 186) | 17.4 % (23 / 132) |
| plan failures, in-hand 30–60° | 12.3 % (36 / 292) | 16.6 % (52 / 313) |
| plan failures, in-hand 60–° | 2.3 % (9 / 393) | 1.6 % (7 / 432) |
| cuRobo path completed (of handed off) | 90.7 % | 79.8 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 80.7 % | 70.4 % |
| insertion success from REACHED | 60.6 % | 53.7 % |

**S-grasp model_9000** plan failures by reason: goal collision 32 (44 % of failures, 2.8 % of planned), path (trajopt) 18 (25 % of failures, 1.6 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 10 (14 % of failures, 0.9 % of planned)

**current (carry model_6500)** plan failures by reason: goal collision 61 (52 % of failures, 5.7 % of planned), path (trajopt) 26 (22 % of failures, 2.4 % of planned), IK impossible 17 (14 % of failures, 1.6 % of planned), goal floor margin 14 (12 % of failures, 1.3 % of planned)

Sources: S-grasp model_9000 = `experiments/day_1207/S_grasp/e2e/hybrid_c9000_s*.pt`; current (carry model_6500) = `experiments/day_1206/E_small_b/e2e/ft14750_s*.pt`
