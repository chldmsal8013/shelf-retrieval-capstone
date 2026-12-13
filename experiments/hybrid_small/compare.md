### small: hybrid (planner v2, fine-tuned insertion) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | hybrid v2 + fine-tuned model_12350 | all-RL |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **31.2 %** (30.5 / 35.2 / 30.9 / 30.9 / 28.9) | **29.3 %** (30.9 / 32.8 / 27.7 / 27.3 / 27.7) |
| hand-off reached | 82.4 % | 57.4 % |
| seated, in-hand 0–15° at the hand-off | 73.8 % (n 183) | 84.4 % (n 167) |
| seated, in-hand 15–30° at the hand-off | 68.6 % (n 137) | 65.7 % (n 108) |
| seated, in-hand 30–60° at the hand-off | 41.2 % (n 308) | 48.8 % (n 205) |
| seated, in-hand 60–° at the hand-off | 10.3 % (n 427) | 24.7 % (n 255) |
| drop termination | 15.1 % | 18.5 % |
| middle segment jerk max p50 / p90 (rad/s³) | 247 / 428 | 15696 / 29856 |
| time to seat p50 / p90 (s, from the episode start) | 5.64 / 9.66 | 6.02 / 9.37 |
| cuRobo plan failures (% of planned) | 11.6 % (122 / 1051) | – |
| plan failures, in-hand 0–15° | 17.6 % (32 / 182) | – |
| plan failures, in-hand 15–30° | 17.5 % (24 / 137) | – |
| plan failures, in-hand 30–60° | 19.5 % (60 / 307) | – |
| plan failures, in-hand 60–° | 1.4 % (6 / 425) | – |
| cuRobo path completed (of handed off) | 80.6 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 72.2 % | – |
| insertion success from REACHED | 52.1 % | – |

**hybrid v2 + fine-tuned model_12350** plan failures by reason: goal collision 64 (52 % of failures, 6.1 % of planned), path (trajopt) 26 (21 % of failures, 2.5 % of planned), goal floor margin 16 (13 % of failures, 1.5 % of planned), IK impossible 16 (13 % of failures, 1.5 % of planned)

Sources: hybrid v2 + fine-tuned model_12350 = `experiments/hybrid_small/e2e/ft12350_s*.pt`; all-RL = `experiments/hybrid_small/e2e/rlonly_s*.pt`
### small: hybrid with the un-fine-tuned insertion, seeds 42 / 7 / 123 (context)

256 envs × seeds 42 / 7 / 123

| metric | hybrid v2 + fine-tuned model_12350 | hybrid v2 + model_9000.pt | all-RL |
|---|---|---|---|
| **seated, 3-seed mean** (per seed) | **32.2 %** (30.5 / 35.2 / 30.9) | **30.2 %** (29.7 / 34.4 / 26.6) | **30.5 %** (30.9 / 32.8 / 27.7) |
| hand-off reached | 81.8 % | 83.3 % | 57.4 % |
| seated, in-hand 0–15° at the hand-off | 74.4 % (n 117) | 72.9 % (n 118) | 83.2 % (n 113) |
| seated, in-hand 15–30° at the hand-off | 70.4 % (n 81) | 67.4 % (n 86) | 75.4 % (n 65) |
| seated, in-hand 30–60° at the hand-off | 40.8 % (n 179) | 32.9 % (n 164) | 46.9 % (n 128) |
| seated, in-hand 60–° at the hand-off | 12.0 % (n 251) | 12.5 % (n 272) | 23.0 % (n 135) |
| drop termination | 16.1 % | 16.3 % | 18.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 248 / 415 | 250 / 418 | 15672 / 29577 |
| time to seat p50 / p90 (s, from the episode start) | 5.72 / 9.95 | 5.96 / 10.10 | 6.12 / 9.62 |
| cuRobo plan failures (% of planned) | 11.4 % (71 / 624) | 9.9 % (63 / 636) | – |
| plan failures, in-hand 0–15° | 15.5 % (18 / 116) | 14.4 % (17 / 118) | – |
| plan failures, in-hand 15–30° | 14.8 % (12 / 81) | 16.5 % (14 / 85) | – |
| plan failures, in-hand 30–60° | 20.8 % (37 / 178) | 17.8 % (29 / 163) | – |
| plan failures, in-hand 60–° | 1.6 % (4 / 249) | 1.1 % (3 / 270) | – |
| cuRobo path completed (of handed off) | 79.6 % | 81.1 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 72.3 % | 73.4 % | – |
| insertion success from REACHED | 54.2 % | 49.4 % | – |

**hybrid v2 + fine-tuned model_12350** plan failures by reason: goal collision 37 (52 % of failures, 5.9 % of planned), path (trajopt) 13 (18 % of failures, 2.1 % of planned), goal floor margin 11 (15 % of failures, 1.8 % of planned), IK impossible 10 (14 % of failures, 1.6 % of planned)

**hybrid v2 + model_9000.pt** plan failures by reason: goal collision 31 (49 % of failures, 4.9 % of planned), goal floor margin 11 (17 % of failures, 1.7 % of planned), IK impossible 11 (17 % of failures, 1.7 % of planned), path (trajopt) 10 (16 % of failures, 1.6 % of planned)

Sources: hybrid v2 + fine-tuned model_12350 = `experiments/hybrid_small/e2e/ft12350_s*.pt`; hybrid v2 + model_9000.pt = `experiments/hybrid_small/e2e/base_s*.pt`; all-RL = `experiments/hybrid_small/e2e/rlonly_s*.pt`
