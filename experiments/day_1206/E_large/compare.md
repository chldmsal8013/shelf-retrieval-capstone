### large: E_large fine-tuned model_12500 vs adopted before (model_9200.pt, planner v1f) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | E_large model_12500 | adopted before (model_9200.pt) | all-RL |
|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **57.3 %** (57.8 / 60.9 / 54.7 / 57.0 / 56.2) | **55.7 %** (55.9 / 57.0 / 56.2 / 55.9 / 53.5) | **45.0 %** (44.1 / 51.2 / 43.4 / 41.4 / 44.9) |
| hand-off reached | 97.3 % | 97.1 % | 86.0 % |
| seated, in-hand 0–15° at the hand-off | 82.7 % (n 411) | 79.9 % (n 408) | 82.8 % (n 378) |
| seated, in-hand 15–30° at the hand-off | 76.2 % (n 369) | 76.4 % (n 368) | 58.8 % (n 335) |
| seated, in-hand 30–60° at the hand-off | 33.8 % (n 308) | 30.3 % (n 307) | 21.7 % (n 254) |
| seated, in-hand 60–° at the hand-off | 5.7 % (n 158) | 8.1 % (n 160) | 8.2 % (n 134) |
| drop termination | 5.4 % | 5.6 % | 12.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 85 / 211 | 86 / 213 | 7348 / 31390 |
| time to seat p50 / p90 (s, from the episode start) | 7.12 / 8.04 | 7.12 / 7.88 | 6.39 / 7.49 |
| cuRobo plan failures (% of planned) | 6.8 % (85 / 1244) | 6.6 % (82 / 1240) | – |
| plan failures, in-hand 0–15° | 3.2 % (13 / 410) | 3.2 % (13 / 407) | – |
| plan failures, in-hand 15–30° | 2.2 % (8 / 369) | 1.9 % (7 / 368) | – |
| plan failures, in-hand 30–60° | 17.3 % (53 / 307) | 16.7 % (51 / 306) | – |
| plan failures, in-hand 60–° | 7.0 % (11 / 158) | 6.9 % (11 / 159) | – |
| cuRobo path completed (of handed off) | 92.0 % | 92.2 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 83.5 % | 83.7 % | – |
| insertion success from REACHED | 70.3 % | 68.2 % | – |

**E_large model_12500** plan failures by reason: goal collision 49 (58 % of failures, 3.9 % of planned), path (trajopt) 16 (19 % of failures, 1.3 % of planned), goal floor margin 13 (15 % of failures, 1.0 % of planned), IK impossible 7 (8 % of failures, 0.6 % of planned)

**adopted before (model_9200.pt)** plan failures by reason: goal collision 45 (55 % of failures, 3.6 % of planned), path (trajopt) 16 (20 % of failures, 1.3 % of planned), goal floor margin 14 (17 % of failures, 1.1 % of planned), IK impossible 7 (9 % of failures, 0.6 % of planned)

Sources: E_large model_12500 = `experiments/day_1206/E_large/e2e/ft12500_s*.pt`; adopted before (model_9200.pt) = `experiments/hybrid_v2/e2e/v1f_s*.pt`; all-RL = `experiments/hybrid_ft/e2e/rlonly_s*.pt`
