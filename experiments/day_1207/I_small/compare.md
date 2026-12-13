### small rlonly: TiltComp insertion (model_11000) vs current (model_9000.pt)

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | TiltComp model_11000 | current (model_9000.pt) |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **27.4 %** (27.7 / 32.8 / 25.4 / 26.6 / 24.6) | **29.3 %** (30.9 / 32.8 / 27.7 / 27.3 / 27.7) |
| hand-off reached | 57.0 % | 57.4 % |
| seated, in-hand 0–15° at the hand-off | 83.3 % (n 162) | 84.4 % (n 167) |
| seated, in-hand 15–30° at the hand-off | 67.3 % (n 107) | 65.7 % (n 108) |
| seated, in-hand 30–60° at the hand-off | 43.7 % (n 215) | 48.8 % (n 205) |
| seated, in-hand 60–° at the hand-off | 20.4 % (n 245) | 24.7 % (n 255) |
| drop termination | 17.7 % | 18.5 % |
| middle segment jerk max p50 / p90 (rad/s³) | 15689 / 30287 | 15696 / 29856 |
| time to seat p50 / p90 (s, from the episode start) | 5.90 / 9.20 | 6.02 / 9.37 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: TiltComp model_11000 = `experiments/day_1207/I_small/e2e/ft11000_s*.pt`; current (model_9000.pt) = `experiments/hybrid_small/e2e/rlonly_s*.pt`
