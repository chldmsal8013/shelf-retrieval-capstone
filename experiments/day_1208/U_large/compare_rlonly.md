### large rlonly: upright carry model_9000 vs model_8800

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | upright model_9000 | current (carry model_8800) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **48.2 %** (46.5 / 51.2 / 50.8 / 46.9 / 45.7) | **53.9 %** (53.1 / 61.3 / 52.0 / 46.5 / 56.6) |
| hand-off reached | 80.3 % | 85.2 % |
| seated, in-hand 0–15° at the hand-off | 84.1 % (n 333) | 86.1 % (n 381) |
| seated, in-hand 15–30° at the hand-off | 73.5 % (n 298) | 75.0 % (n 340) |
| seated, in-hand 30–60° at the hand-off | 35.5 % (n 259) | 34.7 % (n 242) |
| seated, in-hand 60–° at the hand-off | 18.8 % (n 138) | 18.0 % (n 128) |
| drop termination | 14.9 % | 14.7 % |
| middle segment jerk max p50 / p90 (rad/s³) | 7734 / 31382 | 7325 / 31389 |
| time to seat p50 / p90 (s, from the episode start) | 5.92 / 7.50 | 5.96 / 7.16 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: upright model_9000 = `experiments/day_1208/U_large/e2e/rlonly_c9000_s*.pt`; current (carry model_8800) = `experiments/day_1206/H/e2e/ft12000_s*.pt`
