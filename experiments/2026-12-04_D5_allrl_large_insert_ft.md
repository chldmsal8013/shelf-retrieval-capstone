# D5: large all-RL insertion fine-tune on Reorient V3 hand-overs (2026-12-04)

Largest failure stage in the all-RL table = insertion (large: 39.8 % of episodes). model_5700 (InsertFromBridge-Large-V0) resumed on insert_mix/record/ro_train.pt only, LR 2e-5 fixed, 4 h max; selection: held-out ro_test top 4 (seed 42) -> all-RL e2e 42/7/123 -> best -> 1001/2002.

Held-out post-run evals: `experiments/day_1206/D5/train/evals`; selection log: `experiments/day_1206/queue.log` (D5 lines).

### large all-RL: insertion fine-tuned on V3 hand-overs (model_8000) vs model_5700

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL + model_8000 | all-RL + model_5700 |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **46.7 %** (42.2 / 55.1 / 46.1 / 43.4 / 46.9) | **45.0 %** (44.1 / 51.2 / 43.4 / 41.4 / 44.9) |
| hand-off reached | 85.2 % | 86.0 % |
| seated, in-hand 0–15° at the hand-off | 81.6 % (n 376) | 82.8 % (n 378) |
| seated, in-hand 15–30° at the hand-off | 60.7 % (n 333) | 58.8 % (n 335) |
| seated, in-hand 30–60° at the hand-off | 28.7 % (n 251) | 21.7 % (n 254) |
| seated, in-hand 60–° at the hand-off | 13.0 % (n 131) | 8.2 % (n 134) |
| drop termination | 12.7 % | 12.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 7323 / 31390 | 7348 / 31390 |
| time to seat p50 / p90 (s, from the episode start) | 5.94 / 6.79 | 6.39 / 7.49 |
| cuRobo plan failures (% of planned) | – | – |
| plan failures, in-hand 0–15° | – | – |
| plan failures, in-hand 15–30° | – | – |
| plan failures, in-hand 30–60° | – | – |
| plan failures, in-hand 60–° | – | – |
| cuRobo path completed (of handed off) | – | – |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | – |
| insertion success from REACHED | – | – |

Sources: all-RL + model_8000 = `experiments/day_1206/D5/e2e/ft8000_s*.pt`; all-RL + model_5700 = `experiments/hybrid_ft/e2e/rlonly_s*.pt`
