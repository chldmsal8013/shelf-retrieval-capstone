### small: E_small_b fine-tuned model_14750 vs adopted before (model_12350.pt, planner v2) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | E_small_b model_14750 | adopted before (model_12350.pt) | all-RL |
|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **31.7 %** (31.2 / 35.9 / 31.6 / 28.5 / 31.2) | **31.2 %** (30.5 / 35.2 / 30.9 / 30.9 / 28.9) | **29.3 %** (30.9 / 32.8 / 27.7 / 27.3 / 27.7) |
| hand-off reached | 83.6 % | 82.4 % | 57.4 % |
| seated, in-hand 0–15° at the hand-off | 70.9 % (n 189) | 73.8 % (n 183) | 84.4 % (n 167) |
| seated, in-hand 15–30° at the hand-off | 68.2 % (n 132) | 68.6 % (n 137) | 65.7 % (n 108) |
| seated, in-hand 30–60° at the hand-off | 38.9 % (n 314) | 41.2 % (n 308) | 48.8 % (n 205) |
| seated, in-hand 60–° at the hand-off | 13.8 % (n 435) | 10.3 % (n 427) | 24.7 % (n 255) |
| drop termination | 15.2 % | 15.1 % | 18.5 % |
| middle segment jerk max p50 / p90 (rad/s³) | 246 / 436 | 247 / 428 | 15696 / 29856 |
| time to seat p50 / p90 (s, from the episode start) | 5.76 / 9.45 | 5.64 / 9.66 | 6.02 / 9.37 |
| cuRobo plan failures (% of planned) | 11.1 % (118 / 1066) | 11.6 % (122 / 1051) | – |
| plan failures, in-hand 0–15° | 19.0 % (36 / 189) | 17.6 % (32 / 182) | – |
| plan failures, in-hand 15–30° | 17.4 % (23 / 132) | 17.5 % (24 / 137) | – |
| plan failures, in-hand 30–60° | 16.6 % (52 / 313) | 19.5 % (60 / 307) | – |
| plan failures, in-hand 60–° | 1.6 % (7 / 432) | 1.4 % (6 / 425) | – |
| cuRobo path completed (of handed off) | 79.8 % | 80.6 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 70.4 % | 72.2 % | – |
| insertion success from REACHED | 53.7 % | 52.1 % | – |

**E_small_b model_14750** plan failures by reason: goal collision 61 (52 % of failures, 5.7 % of planned), path (trajopt) 26 (22 % of failures, 2.4 % of planned), IK impossible 17 (14 % of failures, 1.6 % of planned), goal floor margin 14 (12 % of failures, 1.3 % of planned)

**adopted before (model_12350.pt)** plan failures by reason: goal collision 64 (52 % of failures, 6.1 % of planned), path (trajopt) 26 (21 % of failures, 2.5 % of planned), goal floor margin 16 (13 % of failures, 1.5 % of planned), IK impossible 16 (13 % of failures, 1.5 % of planned)

Sources: E_small_b model_14750 = `experiments/day_1206/E_small_b/e2e/ft14750_s*.pt`; adopted before (model_12350.pt) = `experiments/hybrid_small/e2e/ft12350_s*.pt`; all-RL = `experiments/hybrid_small/e2e/rlonly_s*.pt`
