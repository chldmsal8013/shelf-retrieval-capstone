### medium all-RL: TiltComp insertion (model_12500) vs current (model_8800.pt)

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | TiltComp model_12500 | current all-RL |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **44.6 %** (46.1 / 50.4 / 41.4 / 40.2 / 44.9) | **37.4 %** (37.1 / 44.9 / 32.4 / 35.5 / 37.1) |
| hand-off reached | 69.5 % | 69.8 % |
| seated, in-hand 0–15° at the hand-off | 81.2 % (n 133) | 77.4 % (n 137) |
| seated, in-hand 15–30° at the hand-off | 75.9 % (n 158) | 63.1 % (n 168) |
| seated, in-hand 30–60° at the hand-off | 73.3 % (n 389) | 59.3 % (n 383) |
| seated, in-hand 60–° at the hand-off | 27.8 % (n 209) | 19.5 % (n 205) |
| drop termination | 23.0 % | 21.6 % |
| middle segment jerk max p50 / p90 (rad/s³) | 9057 / 19132 | 9057 / 18541 |
| time to seat p50 / p90 (s, from the episode start) | 3.42 / 5.50 | 3.52 / 5.32 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: TiltComp model_12500 = `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`; current all-RL = `experiments/hybrid_medium/e2e/rlonly_s*.pt`
