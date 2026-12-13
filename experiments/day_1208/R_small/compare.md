### small all-RL: Reorient model_18800 (fit to the S-grasp carry) vs model_14500

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | Reorient model_18800 | current (Reorient model_14500) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **45.8 %** (50.0 / 48.8 / 41.0 / 43.0 / 46.1) | **33.3 %** (34.0 / 33.6 / 31.6 / 33.2 / 34.0) |
| hand-off reached | 73.2 % | 73.5 % |
| seated, in-hand 0–15° at the hand-off | 94.4 % (n 252) | 79.2 % (n 245) |
| seated, in-hand 15–30° at the hand-off | 88.9 % (n 189) | 52.1 % (n 188) |
| seated, in-hand 30–60° at the hand-off | 57.7 % (n 189) | 48.5 % (n 204) |
| seated, in-hand 60–° at the hand-off | 23.1 % (n 307) | 11.5 % (n 304) |
| drop termination | 16.6 % | 25.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 8833 / 15976 | 15776 / 27881 |
| time to seat p50 / p90 (s, from the episode start) | 5.38 / 8.05 | 5.60 / 8.88 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: Reorient model_18800 = `experiments/day_1208/R_small/e2e/r18800_s*.pt`; current (Reorient model_14500) = `experiments/day_1207/S_grasp/e2e/rlonly_c9000_s*.pt`
