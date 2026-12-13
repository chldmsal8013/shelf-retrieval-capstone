### large all-RL: TiltComp insertion (model_12000) vs model_5700 vs D5

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | TiltComp model_12000 | model_5700 (12-03, 45.0 %) | D5 release-style fine-tune model_8000 |
|---|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.9 %** (53.1 / 61.3 / 52.0 / 46.5 / 56.6) | **45.0 %** (44.1 / 51.2 / 43.4 / 41.4 / 44.9) | **46.7 %** (42.2 / 55.1 / 46.1 / 43.4 / 46.9) |
| hand-off reached | 85.2 % | 86.0 % | 85.2 % |
| seated, in-hand 0–15° at the hand-off | 86.1 % (n 381) | 82.8 % (n 378) | 81.6 % (n 376) |
| seated, in-hand 15–30° at the hand-off | 75.0 % (n 340) | 58.8 % (n 335) | 60.7 % (n 333) |
| seated, in-hand 30–60° at the hand-off | 34.7 % (n 242) | 21.7 % (n 254) | 28.7 % (n 251) |
| seated, in-hand 60–° at the hand-off | 18.0 % (n 128) | 8.2 % (n 134) | 13.0 % (n 131) |
| drop termination | 14.7 % | 12.1 % | 12.7 % |
| middle segment jerk max p50 / p90 (rad/s³) | 7325 / 31389 | 7348 / 31390 | 7323 / 31390 |
| time to seat p50 / p90 (s, from the episode start) | 5.96 / 7.16 | 6.39 / 7.49 | 5.94 / 6.79 |
| cuRobo plan failures (% of planned) | – | – | – |
| plan failures, in-hand 0–15° | – | – | – |
| plan failures, in-hand 15–30° | – | – | – |
| plan failures, in-hand 30–60° | – | – | – |
| plan failures, in-hand 60–° | – | – | – |
| cuRobo path completed (of handed off) | – | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – | – |
| insertion success from REACHED | – | – | – |

Sources: TiltComp model_12000 = `experiments/day_1206/H/e2e/ft12000_s*.pt`; model_5700 (12-03, 45.0 %) = `experiments/hybrid_ft/e2e/rlonly_s*.pt`; D5 release-style fine-tune model_8000 = `experiments/day_1206/D5/e2e/ft8000_s*.pt`
