### small: hybrid planner v2 v1-first vs v2 (same insertion model_12350) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | hybrid v2 v1-first + model_12350 | hybrid v2 + model_12350 | all-RL |
|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **28.7 %** (30.1 / 30.5 / 27.0 / 28.9 / 27.3) | **31.2 %** (30.5 / 35.2 / 30.9 / 30.9 / 28.9) | **29.3 %** (30.9 / 32.8 / 27.7 / 27.3 / 27.7) |
| hand-off reached | 80.6 % | 82.4 % | 57.4 % |
| seated, in-hand 0–15° at the hand-off | 72.4 % (n 174) | 73.8 % (n 183) | 84.4 % (n 167) |
| seated, in-hand 15–30° at the hand-off | 69.7 % (n 132) | 68.6 % (n 137) | 65.7 % (n 108) |
| seated, in-hand 30–60° at the hand-off | 37.3 % (n 314) | 41.2 % (n 308) | 48.8 % (n 205) |
| seated, in-hand 60–° at the hand-off | 8.0 % (n 412) | 10.3 % (n 427) | 24.7 % (n 255) |
| drop termination | 16.0 % | 15.1 % | 18.5 % |
| middle segment jerk max p50 / p90 (rad/s³) | 244 / 436 | 247 / 428 | 15696 / 29856 |
| time to seat p50 / p90 (s, from the episode start) | 5.60 / 9.16 | 5.64 / 9.66 | 6.02 / 9.37 |
| cuRobo plan failures (% of planned) | 12.1 % (124 / 1025) | 11.6 % (122 / 1051) | – |
| plan failures, in-hand 0–15° | 16.2 % (28 / 173) | 17.6 % (32 / 182) | – |
| plan failures, in-hand 15–30° | 15.2 % (20 / 132) | 17.5 % (24 / 137) | – |
| plan failures, in-hand 30–60° | 21.8 % (68 / 312) | 19.5 % (60 / 307) | – |
| plan failures, in-hand 60–° | 2.0 % (8 / 408) | 1.4 % (6 / 425) | – |
| cuRobo path completed (of handed off) | 79.9 % | 80.6 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 70.3 % | 72.2 % | – |
| insertion success from REACHED | 50.6 % | 52.1 % | – |

**hybrid v2 v1-first + model_12350** plan failures by reason: goal collision 66 (53 % of failures, 6.4 % of planned), path (trajopt) 25 (20 % of failures, 2.4 % of planned), goal floor margin 18 (15 % of failures, 1.8 % of planned), IK impossible 15 (12 % of failures, 1.5 % of planned)

**hybrid v2 + model_12350** plan failures by reason: goal collision 64 (52 % of failures, 6.1 % of planned), path (trajopt) 26 (21 % of failures, 2.5 % of planned), goal floor margin 16 (13 % of failures, 1.5 % of planned), IK impossible 16 (13 % of failures, 1.5 % of planned)

Sources: hybrid v2 v1-first + model_12350 = `experiments/day_1206/B/small/v1f_s*.pt`; hybrid v2 + model_12350 = `experiments/hybrid_small/e2e/ft12350_s*.pt`; all-RL = `experiments/hybrid_small/e2e/rlonly_s*.pt`
