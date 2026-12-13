### large: hybrid planner v2 with v1-first goal vs v2 vs v1 (same insertion model_9200) vs all-RL

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | hybrid v2 v1-first + model_9200 | hybrid v2 + model_9200 | hybrid v1 + model_9200 | all-RL (V3) |
|---|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **55.7 %** (55.9 / 57.0 / 56.2 / 55.9 / 53.5) | **49.8 %** (49.6 / 53.9 / 47.3 / 48.0 / 50.4) | **52.3 %** (52.3 / 57.8 / 48.8 / 50.4 / 52.0) | **45.0 %** (44.1 / 51.2 / 43.4 / 41.4 / 44.9) |
| hand-off reached | 97.1 % | 96.7 % | 96.6 % | 86.0 % |
| seated, in-hand 0–15° at the hand-off | 79.9 % (n 408) | 64.7 % (n 408) | 77.7 % (n 400) | 82.8 % (n 378) |
| seated, in-hand 15–30° at the hand-off | 76.4 % (n 368) | 73.0 % (n 370) | 71.3 % (n 373) | 58.8 % (n 335) |
| seated, in-hand 30–60° at the hand-off | 30.3 % (n 307) | 30.9 % (n 301) | 25.6 % (n 316) | 21.7 % (n 254) |
| seated, in-hand 60–° at the hand-off | 8.1 % (n 160) | 6.9 % (n 159) | 7.5 % (n 147) | 8.2 % (n 134) |
| drop termination | 5.6 % | 6.4 % | 5.2 % | 12.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 86 / 213 | 86 / 210 | 79 / 188 | 7348 / 31390 |
| time to seat p50 / p90 (s, from the episode start) | 7.12 / 7.88 | 7.15 / 7.91 | 7.12 / 7.81 | 6.39 / 7.49 |
| cuRobo plan failures (% of planned) | 6.6 % (82 / 1240) | 7.0 % (86 / 1236) | 18.9 % (233 / 1235) | – |
| plan failures, in-hand 0–15° | 3.2 % (13 / 407) | 3.9 % (16 / 407) | 6.5 % (26 / 400) | – |
| plan failures, in-hand 15–30° | 1.9 % (7 / 368) | 1.6 % (6 / 370) | 11.3 % (42 / 373) | – |
| plan failures, in-hand 30–60° | 16.7 % (51 / 306) | 18.0 % (54 / 300) | 37.5 % (118 / 315) | – |
| plan failures, in-hand 60–° | 6.9 % (11 / 159) | 6.3 % (10 / 159) | 32.0 % (47 / 147) | – |
| cuRobo path completed (of handed off) | 92.2 % | 91.8 % | 80.1 % | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 83.7 % | 83.6 % | 74.3 % | – |
| insertion success from REACHED | 68.2 % | 61.4 % | 72.4 % | – |

**hybrid v2 v1-first + model_9200** plan failures by reason: goal collision 45 (55 % of failures, 3.6 % of planned), path (trajopt) 16 (20 % of failures, 1.3 % of planned), goal floor margin 14 (17 % of failures, 1.1 % of planned), IK impossible 7 (9 % of failures, 0.6 % of planned)

**hybrid v2 + model_9200** plan failures by reason: goal collision 52 (60 % of failures, 4.2 % of planned), path (trajopt) 19 (22 % of failures, 1.5 % of planned), goal floor margin 10 (12 % of failures, 0.8 % of planned), IK impossible 5 (6 % of failures, 0.4 % of planned)

**hybrid v1 + model_9200** plan failures by reason: goal collision 111 (48 % of failures, 9.0 % of planned), path (trajopt) 101 (43 % of failures, 8.2 % of planned), IK impossible 16 (7 % of failures, 1.3 % of planned), joint range (goal) 5 (2 % of failures, 0.4 % of planned)

Sources: hybrid v2 v1-first + model_9200 = `experiments/hybrid_v2/e2e/v1f_s*.pt`; hybrid v2 + model_9200 = `experiments/hybrid_v2/e2e/v2_s*.pt`; hybrid v1 + model_9200 = `experiments/hybrid_ft/e2e/ft9200_s*.pt`; all-RL (V3) = `experiments/hybrid_ft/e2e/rlonly_s*.pt`
