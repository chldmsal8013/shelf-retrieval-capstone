# I: TiltComp insertion for medium / small all-RL (2026-12-06)

Conditional stage after H (user request 12-03): runs only if H's best candidate beats the large all-RL result adopted before H by >= +2.0 points on the 42 / 7 / 123 mean. Same tilt / axis-distance progress rewards as Place-InsertTiltComp-Large-V0 (Place-InsertTiltComp-Medium-V0 / -Small-V0, `config/ur5/tiltcomp_gears_env_cfg.py`); start: each gear's current all-RL insertion (medium model_8800, small model_9000; 45 inputs, so no first-layer change) on its Reorient hand-over states (experiments/gear_<g>/record/switch_train.pt, held-out switch_test.pt), LR 2e-5 fixed, up to 8 h per gear, medium first. Selection and adoption as D5 / H. Script `experiments/day_1206/stage_I.sh`.

**Gate:** run: H model_12000 42/7/123 55.47 % vs large all-RL before H (D5 model_8000) 47.79 % (>= +2.0)

## medium

**Status:** adopted: model_12500 5 seeds 44.61 % > current 37.42 %

Held-out seated (seed 42): 9000: 60.2 %, 9500: 54.7 %, 10000: 57.8 %, 10500: 54.3 %, 11000: 61.7 %, 11500: 62.1 %, 12000: 64.5 %, 12500: 66.8 %, 13000: 66.0 %, 13500: 64.5 %, 14000: 68.0 %, 14500: 59.0 %, 15000: 61.7 %, 15500: 64.8 %, 15750: 64.1 %

| candidate | all-RL e2e seated per seed | mean 42/7/123 | 5-seed mean |
|---|---|---|---|
| model_12500 | 42: 46.1 / 7: 50.4 / 123: 41.4 / 1001: 40.2 / 2002: 44.9 | 46.0 % | 44.6 % |
| model_13000 | 42: 40.6 / 7: 47.7 / 123: 39.8 | 42.7 % | – |
| model_14000 | 42: 43.4 / 7: 48.8 / 123: 40.2 | 44.1 % | – |
| model_15500 | 42: 44.9 / 7: 49.2 / 123: 41.4 | 45.2 % | – |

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

## small

**Status:** 시간 부족으로 미실행 (12-05 재부팅 후 일정 재조정: I는 medium만, 사용자 결정)

