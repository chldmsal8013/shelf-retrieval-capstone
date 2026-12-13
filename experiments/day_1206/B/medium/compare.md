### medium: hybrid planner v2 v1-first vs v2 (same insertion model_12000) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | hybrid v2 v1-first + model_12000 | hybrid v2 + model_12000 | all-RL |
|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.7 %** (55.9 / 53.9 / 52.7 / 51.2 / 54.7) | **55.8 %** (56.6 / 59.0 / 54.7 / 53.9 / 54.7) | **37.4 %** (37.1 / 44.9 / 32.4 / 35.5 / 37.1) |
| hand-off reached | 96.3 % | 96.8 % | 69.8 % |
| seated, in-hand 0–15° at the hand-off | 87.0 % (n 407) | 85.2 % (n 413) | 77.4 % (n 137) |
| seated, in-hand 15–30° at the hand-off | 57.7 % (n 208) | 67.0 % (n 206) | 63.1 % (n 168) |
| seated, in-hand 30–60° at the hand-off | 50.8 % (n 378) | 53.7 % (n 378) | 59.3 % (n 383) |
| seated, in-hand 60–° at the hand-off | 8.7 % (n 240) | 8.7 % (n 242) | 19.5 % (n 205) |
| drop termination | 6.2 % | 6.6 % | 21.6 % |
| middle segment jerk max p50 / p90 (rad/s³) | 216 / 1450 | 215 / 1499 | 9057 / 18541 |
| time to seat p50 / p90 (s, from the episode start) | 5.12 / 6.36 | 5.30 / 6.38 | 3.52 / 5.32 |
| cuRobo plan failures (% of planned) | 5.8 % (71 / 1233) | 6.4 % (79 / 1239) | – |
| plan failures, in-hand 0–15° | 3.7 % (15 / 407) | 3.9 % (16 / 413) | – |
| plan failures, in-hand 15–30° | 6.2 % (13 / 208) | 5.8 % (12 / 206) | – |
| plan failures, in-hand 30–60° | 8.5 % (32 / 378) | 9.5 % (36 / 378) | – |
| plan failures, in-hand 60–° | 4.6 % (11 / 240) | 6.2 % (15 / 242) | – |
| cuRobo path completed (of handed off) | 93.2 % | 92.3 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 76.8 % | 76.1 % | – |
| insertion success from REACHED | 72.1 % | 75.1 % | – |

**hybrid v2 v1-first + model_12000** plan failures by reason: goal collision 33 (46 % of failures, 2.7 % of planned), goal floor margin 19 (27 % of failures, 1.5 % of planned), IK impossible 10 (14 % of failures, 0.8 % of planned), path (trajopt) 9 (13 % of failures, 0.7 % of planned)

**hybrid v2 + model_12000** plan failures by reason: goal collision 39 (49 % of failures, 3.1 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), IK impossible 10 (13 % of failures, 0.8 % of planned), path (trajopt) 9 (11 % of failures, 0.7 % of planned)

Sources: hybrid v2 v1-first + model_12000 = `experiments/day_1206/B/medium/v1f_s*.pt`; hybrid v2 + model_12000 = `experiments/hybrid_medium/e2e/ft12000_s*.pt`; all-RL = `experiments/hybrid_medium/e2e/rlonly_s*.pt`
