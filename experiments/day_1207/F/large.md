### large

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.9 %** (53.1 / 61.3 / 52.0 / 46.5 / 56.6) | **57.3 %** (57.8 / 60.9 / 54.7 / 57.0 / 56.2) |
| hand-off reached | 85.2 % | 97.3 % |
| seated, in-hand 0–15° at the hand-off | 86.1 % (n 381) | 82.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 75.0 % (n 340) | 76.2 % (n 369) |
| seated, in-hand 30–60° at the hand-off | 34.7 % (n 242) | 33.8 % (n 308) |
| seated, in-hand 60–° at the hand-off | 18.0 % (n 128) | 5.7 % (n 158) |
| drop termination | 14.7 % | 5.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 7325 / 31389 | 85 / 211 |
| time to seat p50 / p90 (s, from the episode start) | 5.96 / 7.16 | 7.12 / 8.04 |
| cuRobo plan failures (% of planned) | – | 6.8 % (85 / 1244) |
| plan failures, in-hand 0–15° | – | 3.2 % (13 / 410) |
| plan failures, in-hand 15–30° | – | 2.2 % (8 / 369) |
| plan failures, in-hand 30–60° | – | 17.3 % (53 / 307) |
| plan failures, in-hand 60–° | – | 7.0 % (11 / 158) |
| cuRobo path completed (of handed off) | – | 92.0 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 83.5 % |
| insertion success from REACHED | – | 70.3 % |

**hybrid** plan failures by reason: goal collision 49 (58 % of failures, 3.9 % of planned), path (trajopt) 16 (19 % of failures, 1.3 % of planned), goal floor margin 13 (15 % of failures, 1.0 % of planned), IK impossible 7 (8 % of failures, 0.6 % of planned)

Sources: all-RL = `experiments/day_1206/H/e2e/ft12000_s*.pt`; hybrid = `experiments/day_1206/E_large/e2e/ft12500_s*.pt`
