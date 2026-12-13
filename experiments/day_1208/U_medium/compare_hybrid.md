### medium hybrid: upright carry model_8250 vs model_4600

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | upright model_8250 | current (carry model_4600) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **59.1 %** (62.1 / 62.9 / 52.7 / 60.9 / 57.0) | **59.7 %** (60.2 / 62.5 / 59.8 / 58.2 / 57.8) |
| hand-off reached | 95.9 % | 96.6 % |
| seated, in-hand 0–15° at the hand-off | 79.4 % (n 131) | 84.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 79.3 % (n 536) | 77.7 % (n 206) |
| seated, in-hand 30–60° at the hand-off | 59.8 % (n 341) | 61.6 % (n 370) |
| seated, in-hand 60–° at the hand-off | 11.0 % (n 219) | 11.2 % (n 249) |
| drop termination | 6.8 % | 6.3 % |
| middle segment jerk max p50 / p90 (rad/s³) | 160 / 316 | 215 / 1488 |
| time to seat p50 / p90 (s, from the episode start) | 5.42 / 6.96 | 5.18 / 6.29 |
| cuRobo plan failures (% of planned) | 4.7 % (58 / 1227) | 6.3 % (78 / 1236) |
| plan failures, in-hand 0–15° | 6.9 % (9 / 131) | 3.6 % (15 / 411) |
| plan failures, in-hand 15–30° | 3.2 % (17 / 536) | 4.9 % (10 / 206) |
| plan failures, in-hand 30–60° | 8.5 % (29 / 341) | 9.5 % (35 / 370) |
| plan failures, in-hand 60–° | 1.4 % (3 / 219) | 7.2 % (18 / 249) |
| cuRobo path completed (of handed off) | 94.7 % | 92.6 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 84.0 % | 76.2 % |
| insertion success from REACHED | 73.0 % | 80.7 % |

**upright model_8250** plan failures by reason: goal collision 32 (55 % of failures, 2.6 % of planned), goal floor margin 10 (17 % of failures, 0.8 % of planned), path (trajopt) 9 (16 % of failures, 0.7 % of planned), IK impossible 7 (12 % of failures, 0.6 % of planned)

**current (carry model_4600)** plan failures by reason: goal collision 37 (47 % of failures, 3.0 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), path (trajopt) 11 (14 % of failures, 0.9 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

Sources: upright model_8250 = `experiments/day_1208/U_medium/e2e/hybrid_c8250_s*.pt`; current (carry model_4600) = `experiments/day_1207/J_medium/e2e/ft16500_s*.pt`
