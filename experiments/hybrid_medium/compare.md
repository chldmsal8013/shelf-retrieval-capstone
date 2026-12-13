### medium: hybrid (planner v2, fine-tuned insertion) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | hybrid v2 + fine-tuned model_12000 | all-RL |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **55.8 %** (56.6 / 59.0 / 54.7 / 53.9 / 54.7) | **37.4 %** (37.1 / 44.9 / 32.4 / 35.5 / 37.1) |
| hand-off reached | 96.8 % | 69.8 % |
| seated, in-hand 0–15° at the hand-off | 85.2 % (n 413) | 77.4 % (n 137) |
| seated, in-hand 15–30° at the hand-off | 67.0 % (n 206) | 63.1 % (n 168) |
| seated, in-hand 30–60° at the hand-off | 53.7 % (n 378) | 59.3 % (n 383) |
| seated, in-hand 60–° at the hand-off | 8.7 % (n 242) | 19.5 % (n 205) |
| drop termination | 6.6 % | 21.6 % |
| middle segment jerk max p50 / p90 (rad/s³) | 215 / 1499 | 9057 / 18541 |
| time to seat p50 / p90 (s, from the episode start) | 5.30 / 6.38 | 3.52 / 5.32 |
| cuRobo plan failures (% of planned) | 6.4 % (79 / 1239) | – |
| plan failures, in-hand 0–15° | 3.9 % (16 / 413) | – |
| plan failures, in-hand 15–30° | 5.8 % (12 / 206) | – |
| plan failures, in-hand 30–60° | 9.5 % (36 / 378) | – |
| plan failures, in-hand 60–° | 6.2 % (15 / 242) | – |
| cuRobo path completed (of handed off) | 92.3 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 76.1 % | – |
| insertion success from REACHED | 75.1 % | – |

**hybrid v2 + fine-tuned model_12000** plan failures by reason: goal collision 39 (49 % of failures, 3.1 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), IK impossible 10 (13 % of failures, 0.8 % of planned), path (trajopt) 9 (11 % of failures, 0.7 % of planned)

Sources: hybrid v2 + fine-tuned model_12000 = `experiments/hybrid_medium/e2e/ft12000_s*.pt`; all-RL = `experiments/hybrid_medium/e2e/rlonly_s*.pt`
### medium: hybrid with the un-fine-tuned insertion, seeds 42 / 7 / 123 (context)

256 envs × seeds 42 / 7 / 123

| metric | hybrid v2 + fine-tuned model_12000 | hybrid v2 + model_8800.pt | all-RL |
|---|---|---|---|
| **seated, 3-seed mean** (per seed) | **56.8 %** (56.6 / 59.0 / 54.7) | **52.6 %** (51.2 / 54.7 / 52.0) | **38.2 %** (37.1 / 44.9 / 32.4) |
| hand-off reached | 97.5 % | 96.9 % | 70.1 % |
| seated, in-hand 0–15° at the hand-off | 83.9 % (n 255) | 74.4 % (n 254) | 81.0 % (n 84) |
| seated, in-hand 15–30° at the hand-off | 70.2 % (n 114) | 70.4 % (n 115) | 65.4 % (n 104) |
| seated, in-hand 30–60° at the hand-off | 56.5 % (n 232) | 55.9 % (n 229) | 62.4 % (n 221) |
| seated, in-hand 60–° at the hand-off | 7.4 % (n 148) | 4.1 % (n 146) | 14.7 % (n 129) |
| drop termination | 5.6 % | 6.6 % | 21.7 % |
| middle segment jerk max p50 / p90 (rad/s³) | 210 / 1532 | 210 / 1565 | 8944 / 18242 |
| time to seat p50 / p90 (s, from the episode start) | 5.30 / 6.32 | 5.34 / 6.32 | 3.52 / 5.34 |
| cuRobo plan failures (% of planned) | 7.3 % (55 / 749) | 7.3 % (54 / 744) | – |
| plan failures, in-hand 0–15° | 4.3 % (11 / 255) | 4.3 % (11 / 254) | – |
| plan failures, in-hand 15–30° | 6.1 % (7 / 114) | 5.2 % (6 / 115) | – |
| plan failures, in-hand 30–60° | 11.2 % (26 / 232) | 11.4 % (26 / 229) | – |
| plan failures, in-hand 60–° | 7.4 % (11 / 148) | 7.5 % (11 / 146) | – |
| cuRobo path completed (of handed off) | 91.5 % | 91.7 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 76.1 % | 76.6 % | – |
| insertion success from REACHED | 76.0 % | 70.4 % | – |

**hybrid v2 + fine-tuned model_12000** plan failures by reason: goal collision 23 (42 % of failures, 3.1 % of planned), goal floor margin 17 (31 % of failures, 2.3 % of planned), IK impossible 8 (15 % of failures, 1.1 % of planned), path (trajopt) 7 (13 % of failures, 0.9 % of planned)

**hybrid v2 + model_8800.pt** plan failures by reason: goal collision 22 (41 % of failures, 3.0 % of planned), goal floor margin 17 (31 % of failures, 2.3 % of planned), IK impossible 8 (15 % of failures, 1.1 % of planned), path (trajopt) 7 (13 % of failures, 0.9 % of planned)

Sources: hybrid v2 + fine-tuned model_12000 = `experiments/hybrid_medium/e2e/ft12000_s*.pt`; hybrid v2 + model_8800.pt = `experiments/hybrid_medium/e2e/base_s*.pt`; all-RL = `experiments/hybrid_medium/e2e/rlonly_s*.pt`
