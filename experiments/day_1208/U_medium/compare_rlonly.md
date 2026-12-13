### medium rlonly: upright carry model_8250 vs model_4600

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | upright model_8250 | current (carry model_4600) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **8.6 %** (6.2 / 10.5 / 9.4 / 8.6 / 8.2) | **44.6 %** (46.1 / 50.4 / 41.4 / 40.2 / 44.9) |
| hand-off reached | 72.8 % | 69.5 % |
| seated, in-hand 0–15° at the hand-off | 7.4 % (n 122) | 81.2 % (n 133) |
| seated, in-hand 15–30° at the hand-off | 16.6 % (n 314) | 75.9 % (n 158) |
| seated, in-hand 30–60° at the hand-off | 8.8 % (n 285) | 73.3 % (n 389) |
| seated, in-hand 60–° at the hand-off | 11.4 % (n 211) | 27.8 % (n 209) |
| drop termination | 25.2 % | 23.0 % |
| middle segment jerk max p50 / p90 (rad/s³) | 27772 / 31415 | 9057 / 19132 |
| time to seat p50 / p90 (s, from the episode start) | 7.60 / 9.06 | 3.42 / 5.50 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: upright model_8250 = `experiments/day_1208/U_medium/e2e/rlonly_c8250_s*.pt`; current (carry model_4600) = `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`
