### medium

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **44.6 %** (46.1 / 50.4 / 41.4 / 40.2 / 44.9) | **58.3 %** (61.3 / 58.6 / 57.0 / 57.4 / 57.0) |
| hand-off reached | 69.5 % | 96.6 % |
| seated, in-hand 0–15° at the hand-off | 81.2 % (n 133) | 84.5 % (n 412) |
| seated, in-hand 15–30° at the hand-off | 75.9 % (n 158) | 75.5 % (n 204) |
| seated, in-hand 30–60° at the hand-off | 73.3 % (n 389) | 59.3 % (n 376) |
| seated, in-hand 60–° at the hand-off | 27.8 % (n 209) | 8.6 % (n 244) |
| drop termination | 23.0 % | 6.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 9057 / 19132 | 216 / 1488 |
| time to seat p50 / p90 (s, from the episode start) | 3.42 / 5.50 | 5.24 / 6.28 |
| cuRobo plan failures (% of planned) | – | 6.2 % (77 / 1236) |
| plan failures, in-hand 0–15° | – | 3.6 % (15 / 412) |
| plan failures, in-hand 15–30° | – | 5.4 % (11 / 204) |
| plan failures, in-hand 30–60° | – | 9.3 % (35 / 376) |
| plan failures, in-hand 60–° | – | 6.6 % (16 / 244) |
| cuRobo path completed (of handed off) | – | 92.7 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 76.6 % |
| insertion success from REACHED | – | 78.2 % |

**hybrid** plan failures by reason: goal collision 36 (47 % of failures, 2.9 % of planned), goal floor margin 22 (29 % of failures, 1.8 % of planned), path (trajopt) 10 (13 % of failures, 0.8 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

Sources: all-RL = `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`; hybrid = `experiments/day_1206/E_medium/e2e/ft15350_s*.pt`
