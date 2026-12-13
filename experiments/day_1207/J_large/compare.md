### large hybrid: TiltComp insertion (model_12500) vs current (model_12500.pt)

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | TiltComp model_12500 | current (model_12500.pt) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **57.7 %** (57.8 / 59.0 / 55.5 / 60.2 / 55.9) | **57.3 %** (57.8 / 60.9 / 54.7 / 57.0 / 56.2) |
| hand-off reached | 97.3 % | 97.3 % |
| seated, in-hand 0–15° at the hand-off | 84.0 % (n 407) | 82.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 76.2 % (n 369) | 76.2 % (n 369) |
| seated, in-hand 30–60° at the hand-off | 35.2 % (n 310) | 33.8 % (n 308) |
| seated, in-hand 60–° at the hand-off | 3.8 % (n 160) | 5.7 % (n 158) |
| drop termination | 5.6 % | 5.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 86 / 211 | 85 / 211 |
| time to seat p50 / p90 (s, from the episode start) | 7.12 / 7.95 | 7.12 / 8.04 |
| cuRobo plan failures (% of planned) | 6.8 % (85 / 1242) | 6.8 % (85 / 1244) |
| plan failures, in-hand 0–15° | 3.0 % (12 / 406) | 3.2 % (13 / 410) |
| plan failures, in-hand 15–30° | 2.2 % (8 / 369) | 2.2 % (8 / 369) |
| plan failures, in-hand 30–60° | 17.5 % (54 / 308) | 17.3 % (53 / 307) |
| plan failures, in-hand 60–° | 6.9 % (11 / 159) | 7.0 % (11 / 158) |
| cuRobo path completed (of handed off) | 92.1 % | 92.0 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 83.3 % | 83.5 % |
| insertion success from REACHED | 70.8 % | 70.3 % |

**TiltComp model_12500** plan failures by reason: goal collision 47 (55 % of failures, 3.8 % of planned), path (trajopt) 19 (22 % of failures, 1.5 % of planned), goal floor margin 12 (14 % of failures, 1.0 % of planned), IK impossible 7 (8 % of failures, 0.6 % of planned)

**current (model_12500.pt)** plan failures by reason: goal collision 49 (58 % of failures, 3.9 % of planned), path (trajopt) 16 (19 % of failures, 1.3 % of planned), goal floor margin 13 (15 % of failures, 1.0 % of planned), IK impossible 7 (8 % of failures, 0.6 % of planned)

Sources: TiltComp model_12500 = `experiments/day_1207/J_large/e2e/ft12500_s*.pt`; current (model_12500.pt) = `experiments/day_1206/E_large/e2e/ft12500_s*.pt`
