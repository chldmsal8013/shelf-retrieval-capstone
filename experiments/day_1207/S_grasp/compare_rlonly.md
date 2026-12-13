### small rlonly: S-grasp carry model_9000 vs model_6500

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | S-grasp model_9000 | current (carry model_6500) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **33.3 %** (34.0 / 33.6 / 31.6 / 33.2 / 34.0) | **29.3 %** (30.9 / 32.8 / 27.7 / 27.3 / 27.7) |
| hand-off reached | 73.5 % | 57.4 % |
| seated, in-hand 0–15° at the hand-off | 79.2 % (n 245) | 84.4 % (n 167) |
| seated, in-hand 15–30° at the hand-off | 52.1 % (n 188) | 65.7 % (n 108) |
| seated, in-hand 30–60° at the hand-off | 48.5 % (n 204) | 48.8 % (n 205) |
| seated, in-hand 60–° at the hand-off | 11.5 % (n 304) | 24.7 % (n 255) |
| drop termination | 25.1 % | 18.5 % |
| middle segment jerk max p50 / p90 (rad/s³) | 15776 / 27881 | 15696 / 29856 |
| time to seat p50 / p90 (s, from the episode start) | 5.60 / 8.88 | 6.02 / 9.37 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: S-grasp model_9000 = `experiments/day_1207/S_grasp/e2e/rlonly_c9000_s*.pt`; current (carry model_6500) = `experiments/hybrid_small/e2e/rlonly_s*.pt`
