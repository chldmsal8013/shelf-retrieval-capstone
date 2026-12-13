### medium: E_medium fine-tuned model_15350 vs adopted before (model_12000.pt, planner v2) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | E_medium model_15350 | adopted before (model_12000.pt) | all-RL |
|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **58.3 %** (61.3 / 58.6 / 57.0 / 57.4 / 57.0) | **55.8 %** (56.6 / 59.0 / 54.7 / 53.9 / 54.7) | **37.4 %** (37.1 / 44.9 / 32.4 / 35.5 / 37.1) |
| hand-off reached | 96.6 % | 96.8 % | 69.8 % |
| seated, in-hand 0–15° at the hand-off | 84.5 % (n 412) | 85.2 % (n 413) | 77.4 % (n 137) |
| seated, in-hand 15–30° at the hand-off | 75.5 % (n 204) | 67.0 % (n 206) | 63.1 % (n 168) |
| seated, in-hand 30–60° at the hand-off | 59.3 % (n 376) | 53.7 % (n 378) | 59.3 % (n 383) |
| seated, in-hand 60–° at the hand-off | 8.6 % (n 244) | 8.7 % (n 242) | 19.5 % (n 205) |
| drop termination | 6.4 % | 6.6 % | 21.6 % |
| middle segment jerk max p50 / p90 (rad/s³) | 216 / 1488 | 215 / 1499 | 9057 / 18541 |
| time to seat p50 / p90 (s, from the episode start) | 5.24 / 6.28 | 5.30 / 6.38 | 3.52 / 5.32 |
| cuRobo plan failures (% of planned) | 6.2 % (77 / 1236) | 6.4 % (79 / 1239) | – |
| plan failures, in-hand 0–15° | 3.6 % (15 / 412) | 3.9 % (16 / 413) | – |
| plan failures, in-hand 15–30° | 5.4 % (11 / 204) | 5.8 % (12 / 206) | – |
| plan failures, in-hand 30–60° | 9.3 % (35 / 376) | 9.5 % (36 / 378) | – |
| plan failures, in-hand 60–° | 6.6 % (16 / 244) | 6.2 % (15 / 242) | – |
| cuRobo path completed (of handed off) | 92.7 % | 92.3 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 76.6 % | 76.1 % | – |
| insertion success from REACHED | 78.2 % | 75.1 % | – |

**E_medium model_15350** plan failures by reason: goal collision 36 (47 % of failures, 2.9 % of planned), goal floor margin 22 (29 % of failures, 1.8 % of planned), path (trajopt) 10 (13 % of failures, 0.8 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

**adopted before (model_12000.pt)** plan failures by reason: goal collision 39 (49 % of failures, 3.1 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), IK impossible 10 (13 % of failures, 0.8 % of planned), path (trajopt) 9 (11 % of failures, 0.7 % of planned)

Sources: E_medium model_15350 = `experiments/day_1206/E_medium/e2e/ft15350_s*.pt`; adopted before (model_12000.pt) = `experiments/hybrid_medium/e2e/ft12000_s*.pt`; all-RL = `experiments/hybrid_medium/e2e/rlonly_s*.pt`
