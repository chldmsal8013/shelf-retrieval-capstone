### small all-RL: Reorient model_22000 (fit to the S-grasp carry) vs model_18800

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | Reorient model_22000 | current (Reorient model_18800) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.4 %** (55.5 / 54.3 / 50.0 / 51.6 / 55.5) | **45.8 %** (50.0 / 48.8 / 41.0 / 43.0 / 46.1) |
| hand-off reached | 73.5 % | 73.2 % |
| seated, in-hand 0–15° at the hand-off | 97.8 % (n 318) | 94.4 % (n 252) |
| seated, in-hand 15–30° at the hand-off | 89.4 % (n 189) | 88.9 % (n 189) |
| seated, in-hand 30–60° at the hand-off | 61.6 % (n 229) | 57.7 % (n 189) |
| seated, in-hand 60–° at the hand-off | 30.2 % (n 205) | 23.1 % (n 307) |
| drop termination | 14.1 % | 16.6 % |
| middle segment jerk max p50 / p90 (rad/s³) | 8816 / 20538 | 8833 / 15976 |
| time to seat p50 / p90 (s, from the episode start) | 2.42 / 6.13 | 5.38 / 8.05 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: Reorient model_22000 = `experiments/day_1211/R2_small/e2e/r22000_s*.pt`; current (Reorient model_18800) = `experiments/day_1208/R_small/e2e/r18800_s*.pt`
