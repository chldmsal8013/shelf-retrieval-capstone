# Final comparison (12-14): all-RL vs cuRobo hybrid, per gear (2026-12-17)

Results adopted up to now (`experiments/day_1214/adopted_*.txt`). A result replaced the previous one only if its 5-seed mean was higher (chosen on 42 / 7 / 123, checked on 1001 / 2002). 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, 12 s episodes, release rule 10° / 0.326. Earlier tables (12-07 = capstone deck v3b, 12-09) are unchanged. The medium hybrid chain uses the 12-14 hand-off rule (lift held 10 steps).

| gear | all-RL 12-09 → **12-14** | hybrid 12-09 → **12-14** | gap (hybrid − all-RL) 12-09 → 12-14 | 확인용 1001 / 2002: all-RL / hybrid |
|---|---|---|---|---|
| large | 53.9 % → **53.9 %** | 57.3 % → **57.3 %** | +3.4 → **+3.4 %p** | 51.6 % / 56.6 % |
| medium | 44.6 % → **44.6 %** | 59.7 % → **64.8 %** | +15.1 → **+20.2 %p** | 42.6 % / 64.8 % |
| small | 45.8 % → **53.4 %** | 47.3 % → **53.4 %** | +1.5 → **+0.0 %p** | 53.5 % / 52.1 % |
| **mean** | **50.6 %** | **58.5 %** | **+7.9 %p** | |

## Changes after 12-09

| stage | what | result |
|---|---|---|
| S2 (12-11) | small carry, upright grasp round 2 (in-hand > 45° cost doubled, LR 1e-5) | hand-off < 60°: 60.7 → 68.4 % (gate only, then refits below) |
| R2 (12-11) | small Reorient refit to the S2 carry | **adopted**: all-RL 45.8 → 53.4 % (확인용 44.5 → 53.5 %) |
| FI2 (12-11) | small hybrid insertion refit to the S2 carry | **adopted**: hybrid 47.3 → 53.4 % (확인용 45.3 → 52.2 %) |
| regrasp v1 / v2 (12-09/10) | put a badly held gear down and grasp it again (16 s episodes) | not adopted: best +2.3 %p, cuRobo cannot turn most 60°+ grasps flat |
| hand-off fix (12-14) | hybrid hand-off only after the lift held 10 steps | **adopted for medium**: 59.9 → 64.8 % (same-code rerun as baseline; 확인용 58.0 → 64.8 %); large / small −0.7 / −0.9 %p |
| grip test (12-14) | eval-only finger stiffness × 3 / friction 1.0 | all lower (policies trained with the original gripper) |
| RM (12-16) | all-RL medium Reorient with stronger drop / slip penalties | model_15500: 5 seeds 44.22 % vs current 44.61 % (not higher); 확인용 1001/2002 42.19 % |
| GF (12-16) | hybrid medium insertion trained with gripper friction 1.0 (simulated gripper changed; not in this table) | model_19000: 5 seeds 54.84 % vs current 64.84 % (not higher); 확인용 1001/2002 54.69 % |

## Adopted policies

| gear | carry | hybrid planner / insertion | all-RL Reorient / insertion |
|---|---|---|---|
| large | CarryFix3 model_8800 | v1f / `2026-12-04_02-58-33_insert_e_E_large/model_12500.pt` | V3 model_10600 / `2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt` |
| medium | CarryFix model_4600 | v2 / `2026-12-06_21-48-10_insert_tc7_J_medium/model_16500.pt` | medium Reorient model_14100 / `2026-12-06_00-46-59_insert_tiltcomp_medium/model_12500.pt` |
| small | S2 `2026-12-11_02-13-10_carry_upright_small2/model_13000` | v2 / `2026-12-11_13-21-37_insert_fi2_hybrid_small/model_18500.pt` | `2026-12-11_08-14-36_reorient_small_sg2/model_22000` / `2026-12-03_00-04-25_insert_small/model_9000.pt` |

## Per gear (compare.py: success per seed, drops, in-hand bins at the hand-off, jerk, time to seat, plan failures)

### large

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.9 %** (53.1 / 61.3 / 52.0 / 46.5 / 56.6) | **57.3 %** (57.8 / 60.9 / 54.7 / 57.0 / 56.2) |
| hand-off reached | 85.2 % | 97.3 % |
| seated, in-hand 0–15° at the hand-off | 86.1 % (n 381) | 82.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 75.0 % (n 340) | 76.2 % (n 369) |
| seated, in-hand 30–60° at the hand-off | 34.7 % (n 242) | 33.8 % (n 308) |
| seated, in-hand 60–° at the hand-off | 18.0 % (n 128) | 5.7 % (n 158) |
| drop termination | 14.7 % | 5.4 % |
| middle segment jerk max p50 / p90 (rad/s³) | 7325 / 31389 | 85 / 211 |
| time to seat p50 / p90 (s, from the episode start) | 5.96 / 7.16 | 7.12 / 8.04 |
| cuRobo plan failures (% of planned) | – | 6.8 % (85 / 1244) |
| plan failures, in-hand 0–15° | – | 3.2 % (13 / 410) |
| plan failures, in-hand 15–30° | – | 2.2 % (8 / 369) |
| plan failures, in-hand 30–60° | – | 17.3 % (53 / 307) |
| plan failures, in-hand 60–° | – | 7.0 % (11 / 158) |
| cuRobo path completed (of handed off) | – | 92.0 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 83.5 % |
| insertion success from REACHED | – | 70.3 % |

**hybrid** plan failures by reason: goal collision 49 (58 % of failures, 3.9 % of planned), path (trajopt) 16 (19 % of failures, 1.3 % of planned), goal floor margin 13 (15 % of failures, 1.0 % of planned), IK impossible 7 (8 % of failures, 0.6 % of planned)

Sources: all-RL = `experiments/day_1206/H/e2e/ft12000_s*.pt`; hybrid = `experiments/day_1206/E_large/e2e/ft12500_s*.pt`


### medium

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **44.6 %** (46.1 / 50.4 / 41.4 / 40.2 / 44.9) | **64.8 %** (67.6 / 66.0 / 60.5 / 65.6 / 64.1) |
| hand-off reached | 69.5 % | 93.0 % |
| seated, in-hand 0–15° at the hand-off | 81.2 % (n 133) | 90.8 % (n 314) |
| seated, in-hand 15–30° at the hand-off | 75.9 % (n 158) | 84.6 % (n 254) |
| seated, in-hand 30–60° at the hand-off | 73.3 % (n 389) | 72.4 % (n 410) |
| seated, in-hand 60–° at the hand-off | 27.8 % (n 209) | 15.1 % (n 212) |
| drop termination | 23.0 % | 8.9 % |
| middle segment jerk max p50 / p90 (rad/s³) | 9057 / 19132 | 178 / 274 |
| time to seat p50 / p90 (s, from the episode start) | 3.42 / 5.50 | 5.54 / 6.84 |
| cuRobo plan failures (% of planned) | – | 5.0 % (59 / 1189) |
| plan failures, in-hand 0–15° | – | 2.9 % (9 / 314) |
| plan failures, in-hand 15–30° | – | 5.9 % (15 / 254) |
| plan failures, in-hand 30–60° | – | 7.1 % (29 / 409) |
| plan failures, in-hand 60–° | – | 2.8 % (6 / 212) |
| cuRobo path completed (of handed off) | – | 94.2 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 89.1 % |
| insertion success from REACHED | – | 77.9 % |

**hybrid** plan failures by reason: goal collision 32 (54 % of failures, 2.7 % of planned), path (trajopt) 14 (24 % of failures, 1.2 % of planned), IK impossible 8 (14 % of failures, 0.7 % of planned), goal floor margin 5 (8 % of failures, 0.4 % of planned)

Sources: all-RL = `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`; hybrid = `experiments/day_1214/hoff/medium_k10_s*.pt`


### small

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **53.4 %** (55.5 / 54.3 / 50.0 / 51.6 / 55.5) | **53.4 %** (55.1 / 57.8 / 49.6 / 50.0 / 54.3) |
| hand-off reached | 73.5 % | 92.6 % |
| seated, in-hand 0–15° at the hand-off | 97.8 % (n 318) | 87.9 % (n 348) |
| seated, in-hand 15–30° at the hand-off | 89.4 % (n 189) | 82.9 % (n 175) |
| seated, in-hand 30–60° at the hand-off | 61.6 % (n 229) | 56.3 % (n 318) |
| seated, in-hand 60–° at the hand-off | 30.2 % (n 205) | 15.4 % (n 344) |
| drop termination | 14.1 % | 10.7 % |
| middle segment jerk max p50 / p90 (rad/s³) | 8816 / 20538 | 356 / 618 |
| time to seat p50 / p90 (s, from the episode start) | 2.42 / 6.13 | 5.28 / 8.22 |
| cuRobo plan failures (% of planned) | – | 6.5 % (76 / 1178) |
| plan failures, in-hand 0–15° | – | 6.5 % (22 / 341) |
| plan failures, in-hand 15–30° | – | 9.1 % (16 / 175) |
| plan failures, in-hand 30–60° | – | 10.4 % (33 / 318) |
| plan failures, in-hand 60–° | – | 1.5 % (5 / 344) |
| cuRobo path completed (of handed off) | – | 91.6 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 84.1 % |
| insertion success from REACHED | – | 68.3 % |

**hybrid** plan failures by reason: goal collision 29 (38 % of failures, 2.5 % of planned), path (trajopt) 19 (25 % of failures, 1.6 % of planned), IK impossible 18 (24 % of failures, 1.5 % of planned), goal floor margin 10 (13 % of failures, 0.8 % of planned)

Sources: all-RL = `experiments/day_1211/R2_small/e2e/r22000_s*.pt`; hybrid = `experiments/day_1211/FI2_hybrid/e2e/i18500_s*.pt`


Reports: `2026-12-11_S2_grasp.md`, `2026-12-11_R2_small.md`, `2026-12-11_FI2_hybrid.md`, `2026-12-10_regrasp_v2bc.md`, `2026-12-13_goodgrasp_failures.md`, `2026-12-14_hoff_fix.md`, `2026-12-14_grip_test.md`, `2026-12-14_RM.md`, `2026-12-14_GF.md`; log `experiments/day_1214/queue.log`.
