### small

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **29.3 %** (30.9 / 32.8 / 27.7 / 27.3 / 27.7) | **31.7 %** (31.2 / 35.9 / 31.6 / 28.5 / 31.2) |
| hand-off reached | 57.4 % | 83.6 % |
| seated, in-hand 0–15° at the hand-off | 84.4 % (n 167) | 70.9 % (n 189) |
| seated, in-hand 15–30° at the hand-off | 65.7 % (n 108) | 68.2 % (n 132) |
| seated, in-hand 30–60° at the hand-off | 48.8 % (n 205) | 38.9 % (n 314) |
| seated, in-hand 60–° at the hand-off | 24.7 % (n 255) | 13.8 % (n 435) |
| drop termination | 18.5 % | 15.2 % |
| middle segment jerk max p50 / p90 (rad/s³) | 15696 / 29856 | 246 / 436 |
| time to seat p50 / p90 (s, from the episode start) | 6.02 / 9.37 | 5.76 / 9.45 |
| cuRobo plan failures (% of planned) | – | 11.1 % (118 / 1066) |
| plan failures, in-hand 0–15° | – | 19.0 % (36 / 189) |
| plan failures, in-hand 15–30° | – | 17.4 % (23 / 132) |
| plan failures, in-hand 30–60° | – | 16.6 % (52 / 313) |
| plan failures, in-hand 60–° | – | 1.6 % (7 / 432) |
| cuRobo path completed (of handed off) | – | 79.8 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 70.4 % |
| insertion success from REACHED | – | 53.7 % |

**hybrid** plan failures by reason: goal collision 61 (52 % of failures, 5.7 % of planned), path (trajopt) 26 (22 % of failures, 2.4 % of planned), IK impossible 17 (14 % of failures, 1.6 % of planned), goal floor margin 14 (12 % of failures, 1.3 % of planned)

Sources: all-RL = `experiments/hybrid_small/e2e/rlonly_s*.pt`; hybrid = `experiments/day_1206/E_small_b/e2e/ft14750_s*.pt`
