# B: medium / small hybrid with the fixed planner (V2_V1FIRST=1) (2026-12-03)

User item 1 (12-03 plan). Planner v2 with v1-first goals (as large stage 4, 12-03), insertion unchanged (medium model_12000, small model_12350), 256 envs × seeds 42 / 7 / 123 / 1001 / 2002. Rule: the v1-first planner is adopted for a gear only if its 5-seed mean is higher than the current v2 value. Script `experiments/day_1206/stage_B.sh`.

| gear | v2 (current): seated 5-seed / plan failures | v1-first: seated 5-seed / plan failures | per seed v1-first (42 / 7 / 123 / 1001 / 2002) | insertion from REACHED v2 → v1-first | adopted planner |
|---|---|---|---|---|---|
| medium | 55.8 % / 6.4 % (79 / 1239) | 53.7 % / 5.8 % (71 / 1233) | 55.9 / 53.9 / 52.7 / 51.2 / 54.7 | 75.1 → 72.1 % | **v2 (kept)** |
| small | 31.2 % / 11.6 % (122 / 1051) | 28.7 % / 12.1 % (124 / 1025) | 30.1 / 30.5 / 27.0 / 28.9 / 27.3 | 52.1 → 50.6 % | **v2 (kept)** |

Plan failure reasons and the full metric tables:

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

