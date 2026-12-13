# H: large all-RL insertion with wrist tilt compensation (Place-InsertTiltComp-Large-V0) (2026-12-06)

**Status:** finished.

User item ② (12-03). Diagnosis: 67 % of the large all-RL insertion-stage failures never met the auto-release condition, 93 % of those with the gear tilted ≥ 10° in the hand. Env = Place-InsertFromBridge-Large-V0 (release rule unchanged: 4 mm, root z 0.326-0.340, tilt < 10°) + progress rewards for the gear axis turning towards vertical (1500 × Δ(1 - min(tilt, 60°) / 60°)) and the gear root moving towards the axle axis (1000 × Δ(1 - min(xy, 20 mm) / 20 mm)). The gear axis (tilt vector) was already observation 42-44, so model_5700 loads unchanged. Start: model_5700; states: Reorient V3 hand-overs (insert_mix/record/ro_train.pt, held-out ro_test.pt); LR 2e-5 fixed, entropy 0.001, 256 envs, action_rate -0.005, training limit 8.0 h (8 h max). Code: `config/ur5/tiltcomp_env_cfg.py`, `experiments/day_1206/train_tiltcomp.py`, `stage_H.sh`.

**Held-out seated (seed 42, ro_test):** 6000: 19.9 %, 6500: 27.7 %, 7000: 47.7 %, 7500: 53.5 %, 8000: 53.9 %, 8500: 65.6 %, 9000: 58.6 %, 9500: 51.2 %, 10000: 64.5 %, 10500: 62.1 %, 11000: 61.7 %, 11500: 58.2 %, 12000: 64.8 %, 12500: 57.8 %, 12600: 61.7 %

Last training progress line: `12-05 23:54:02 MONITOR DONE: wall-clock limit 8.0 h reached at iteration 12634`

| candidate | all-RL e2e seated per seed | mean 42/7/123 | 5-seed mean |
|---|---|---|---|
| model_8500 | 42: 52.7 / 7: 60.2 / 123: 51.2 | 54.7 % | – |
| model_10000 | 42: 51.6 / 7: 57.0 / 123: 48.4 | 52.3 % | – |
| model_10500 | 42: 49.2 / 7: 51.6 / 123: 45.3 | 48.7 % | – |
| model_12000 | 42: 53.1 / 7: 61.3 / 123: 52.0 / 1001: 46.5 / 2002: 56.6 | 55.5 % | 53.9 % |

**Comparison (all-RL large, seated 5-seed mean):**

- model_5700 (12-03 final): 45.0 %
- D5 release-style fine-tune: model_8000 46.7 %
- TiltComp: model_12000.pt 53.9 %

Adopted all-RL large insertion now: `logs/rsl_rl/shelf_retrieval_ur5/2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt` (53.9 %).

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

