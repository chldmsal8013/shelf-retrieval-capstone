### large hybrid: upright carry model_12000 vs model_8800

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | upright model_12000 | current (carry model_8800) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **51.6 %** (46.1 / 57.4 / 57.8 / 49.2 / 47.7) | **57.3 %** (57.8 / 60.9 / 54.7 / 57.0 / 56.2) |
| hand-off reached | 98.4 % | 97.3 % |
| seated, in-hand 0–15° at the hand-off | 68.6 % (n 427) | 82.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 60.0 % (n 450) | 76.2 % (n 369) |
| seated, in-hand 30–60° at the hand-off | 39.1 % (n 235) | 33.8 % (n 308) |
| seated, in-hand 60–° at the hand-off | 4.1 % (n 147) | 5.7 % (n 158) |
| drop termination | 5.2 % | 5.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 86 / 174 | 85 / 211 |
| time to seat p50 / p90 (s, from the episode start) | 7.08 / 8.10 | 7.12 / 8.04 |
| cuRobo plan failures (% of planned) | 3.7 % (47 / 1257) | 6.8 % (85 / 1244) |
| plan failures, in-hand 0–15° | 0.9 % (4 / 426) | 3.2 % (13 / 410) |
| plan failures, in-hand 15–30° | 2.7 % (12 / 450) | 2.2 % (8 / 369) |
| plan failures, in-hand 30–60° | 9.8 % (23 / 235) | 17.3 % (53 / 307) |
| plan failures, in-hand 60–° | 5.5 % (8 / 146) | 7.0 % (11 / 158) |
| cuRobo path completed (of handed off) | 95.0 % | 92.0 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 85.6 % | 83.5 % |
| insertion success from REACHED | 60.9 % | 70.3 % |

**upright model_12000** plan failures by reason: goal collision 31 (66 % of failures, 2.5 % of planned), path (trajopt) 8 (17 % of failures, 0.6 % of planned), goal floor margin 5 (11 % of failures, 0.4 % of planned), IK impossible 3 (6 % of failures, 0.2 % of planned)

**current (carry model_8800)** plan failures by reason: goal collision 49 (58 % of failures, 3.9 % of planned), path (trajopt) 16 (19 % of failures, 1.3 % of planned), goal floor margin 13 (15 % of failures, 1.0 % of planned), IK impossible 7 (8 % of failures, 0.6 % of planned)

Sources: upright model_12000 = `experiments/day_1208/U_large/e2e/hybrid_c12000_s*.pt`; current (carry model_8800) = `experiments/day_1206/E_large/e2e/ft12500_s*.pt`
