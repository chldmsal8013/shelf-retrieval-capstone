### medium hybrid: TiltComp insertion (model_16500) vs current (model_15350.pt)

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | TiltComp model_16500 | current (model_15350.pt) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **59.7 %** (60.2 / 62.5 / 59.8 / 58.2 / 57.8) | **58.3 %** (61.3 / 58.6 / 57.0 / 57.4 / 57.0) |
| hand-off reached | 96.6 % | 96.6 % |
| seated, in-hand 0–15° at the hand-off | 84.7 % (n 411) | 84.5 % (n 412) |
| seated, in-hand 15–30° at the hand-off | 77.7 % (n 206) | 75.5 % (n 204) |
| seated, in-hand 30–60° at the hand-off | 61.6 % (n 370) | 59.3 % (n 376) |
| seated, in-hand 60–° at the hand-off | 11.2 % (n 249) | 8.6 % (n 244) |
| drop termination | 6.3 % | 6.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 215 / 1488 | 216 / 1488 |
| time to seat p50 / p90 (s, from the episode start) | 5.18 / 6.29 | 5.24 / 6.28 |
| cuRobo plan failures (% of planned) | 6.3 % (78 / 1236) | 6.2 % (77 / 1236) |
| plan failures, in-hand 0–15° | 3.6 % (15 / 411) | 3.6 % (15 / 412) |
| plan failures, in-hand 15–30° | 4.9 % (10 / 206) | 5.4 % (11 / 204) |
| plan failures, in-hand 30–60° | 9.5 % (35 / 370) | 9.3 % (35 / 376) |
| plan failures, in-hand 60–° | 7.2 % (18 / 249) | 6.6 % (16 / 244) |
| cuRobo path completed (of handed off) | 92.6 % | 92.7 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | 76.2 % | 76.6 % |
| insertion success from REACHED | 80.7 % | 78.2 % |

**TiltComp model_16500** plan failures by reason: goal collision 37 (47 % of failures, 3.0 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), path (trajopt) 11 (14 % of failures, 0.9 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

**current (model_15350.pt)** plan failures by reason: goal collision 36 (47 % of failures, 2.9 % of planned), goal floor margin 22 (29 % of failures, 1.8 % of planned), path (trajopt) 10 (13 % of failures, 0.8 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

Sources: TiltComp model_16500 = `experiments/day_1207/J_medium/e2e/ft16500_s*.pt`; current (model_15350.pt) = `experiments/day_1206/E_medium/e2e/ft15350_s*.pt`
