### medium

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **44.6 %** (46.1 / 50.4 / 41.4 / 40.2 / 44.9) | **59.7 %** (60.2 / 62.5 / 59.8 / 58.2 / 57.8) |
| hand-off reached | 69.5 % | 96.6 % |
| seated, in-hand 0–15° at the hand-off | 81.2 % (n 133) | 84.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 75.9 % (n 158) | 77.7 % (n 206) |
| seated, in-hand 30–60° at the hand-off | 73.3 % (n 389) | 61.6 % (n 370) |
| seated, in-hand 60–° at the hand-off | 27.8 % (n 209) | 11.2 % (n 249) |
| drop termination | 23.0 % | 6.3 % |
| middle segment jerk max p50 / p90 (rad/s³) | 9057 / 19132 | 215 / 1488 |
| time to seat p50 / p90 (s, from the episode start) | 3.42 / 5.50 | 5.18 / 6.29 |
| cuRobo plan failures (% of planned) | – | 6.3 % (78 / 1236) |
| plan failures, in-hand 0–15° | – | 3.6 % (15 / 411) |
| plan failures, in-hand 15–30° | – | 4.9 % (10 / 206) |
| plan failures, in-hand 30–60° | – | 9.5 % (35 / 370) |
| plan failures, in-hand 60–° | – | 7.2 % (18 / 249) |
| cuRobo path completed (of handed off) | – | 92.6 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 76.2 % |
| insertion success from REACHED | – | 80.7 % |

**hybrid** plan failures by reason: goal collision 37 (47 % of failures, 3.0 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), path (trajopt) 11 (14 % of failures, 0.9 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

Sources: all-RL = `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`; hybrid = `experiments/day_1207/J_medium/e2e/ft16500_s*.pt`
