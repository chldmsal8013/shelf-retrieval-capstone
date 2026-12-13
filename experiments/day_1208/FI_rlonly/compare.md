### small rlonly: insertion model_11000 fitted to the S-grasp carry vs model_9000

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | insertion model_11000 | current chain |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **43.0 %** (48.8 / 45.3 / 39.1 / 39.8 / 42.2) | **45.8 %** (50.0 / 48.8 / 41.0 / 43.0 / 46.1) |
| hand-off reached | 72.9 % | 73.2 % |
| seated, in-hand 0–15° at the hand-off | 90.5 % (n 252) | 94.4 % (n 252) |
| seated, in-hand 15–30° at the hand-off | 81.2 % (n 197) | 88.9 % (n 189) |
| seated, in-hand 30–60° at the hand-off | 52.6 % (n 192) | 57.7 % (n 189) |
| seated, in-hand 60–° at the hand-off | 21.2 % (n 292) | 23.1 % (n 307) |
| drop termination | 19.0 % | 16.6 % |
| middle segment jerk max p50 / p90 (rad/s³) | 8851 / 16122 | 8833 / 15976 |
| time to seat p50 / p90 (s, from the episode start) | 5.34 / 7.94 | 5.38 / 8.05 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: insertion model_11000 = `experiments/day_1208/FI_rlonly/e2e/i11000_s*.pt`; current chain = `experiments/day_1208/R_small/e2e/r18800_s*.pt`
