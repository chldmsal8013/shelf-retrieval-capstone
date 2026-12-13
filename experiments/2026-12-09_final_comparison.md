# Final comparison (12-09): all-RL vs cuRobo hybrid, per gear (2026-12-09)

Results adopted up to 12-09 (`experiments/day_1208/adopted_*.txt`). A result replaced the previous one only if its 5-seed mean was higher (chosen on 42 / 7 / 123, checked on 1001 / 2002). 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, 12 s episodes, release rule 10° / 0.326. The 12-07 table (`2026-12-07_final_comparison.md`, capstone deck v3b) is unchanged.

| gear | all-RL 12-07 → **12-09** | hybrid 12-07 → **12-09** | gap (hybrid − all-RL) 12-07 → 12-09 | 확인용 1001 / 2002: all-RL / hybrid |
|---|---|---|---|---|
| large | 53.9 % → **53.9 %** | 57.3 % → **57.3 %** | +3.4 → **+3.4 %p** | 51.6 % / 56.6 % |
| medium | 44.6 % → **44.6 %** | 59.7 % → **59.7 %** | +15.1 → **+15.1 %p** | 42.6 % / 58.0 % |
| small | 33.3 % → **45.8 %** | 43.5 % → **47.3 %** | +10.2 → **+1.5 %p** | 44.5 % / 45.3 % |
| **mean** | **48.1 %** | **54.8 %** | **+6.7 %p** | |

## Changes after 12-07 (small only)

| stage | what | result |
|---|---|---|
| S-grasp (12-07) | small carry fine-tuned to grasp straight (extra in-hand > 45° cost, knock-over cost) | adopted both chains: hybrid 31.7 → 43.5 %, all-RL 29.3 → 33.3 % (in the 12-07 table) |
| R_small (12-08) | small Reorient fine-tuned on the hand-off states of the S-grasp carry (LR 5e-5, 4 h) | **adopted**: all-RL 33.3 → 45.8 % (확인용 33.6 → 44.5 %), drops 25.1 → 16.6 % |
| FI_rlonly (12-09) | small all-RL insertion fine-tuned on the new Reorient's switch states | not adopted: 43.0 % ≤ 45.8 % |
| FI_hybrid (12-09) | small hybrid insertion fine-tuned on the S-grasp carry's cuRobo end states | **adopted**: hybrid 43.5 → 47.3 % (확인용 42.0 → 45.3 %) |
| U_medium / U_large (12-07/08) | upright grasp for medium / large | not adopted (hand-off was already good; the chain did not take the new grasp) |

**Lesson:** after changing a policy, re-fit the next stage on the states the new policy actually hands over (R_small +12.5 %p); without it the chain can break (U_medium all-RL 44.6 → 8.6 %).

## Adopted policies

| gear | carry | hybrid planner / insertion | all-RL Reorient / insertion |
|---|---|---|---|
| large | CarryFix3 model_8800 | v1f / `2026-12-04_02-58-33_insert_e_E_large/model_12500.pt` | V3 model_10600 / `2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt` |
| medium | CarryFix model_4600 | v2 / `2026-12-06_21-48-10_insert_tc7_J_medium/model_16500.pt` | medium Reorient (unchanged) / `2026-12-06_00-46-59_insert_tiltcomp_medium/model_12500.pt` |
| small | S-grasp `2026-12-07_08-28-34_carry_upright_small/model_9000` | v2 / `2026-12-09_07-09-25_insert_fi_hybrid_small/model_17500.pt` | `2026-12-08_21-18-23_reorient_small_sg/model_18800` / `2026-12-03_00-04-25_insert_small/model_9000.pt` |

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
| **seated, 5-seed mean** (per seed) | **44.6 %** (46.1 / 50.4 / 41.4 / 40.2 / 44.9) | **59.7 %** (60.2 / 62.5 / 59.8 / 58.2 / 57.8) |
| hand-off reached | 69.5 % | 96.6 % |
| seated, in-hand 0–15° at the hand-off | 81.2 % (n 133) | 84.7 % (n 411) |
| seated, in-hand 15–30° at the hand-off | 75.9 % (n 158) | 77.7 % (n 206) |
| seated, in-hand 30–60° at the hand-off | 73.3 % (n 389) | 61.6 % (n 370) |
| seated, in-hand 60–° at the hand-off | 27.8 % (n 209) | 11.2 % (n 249) |
| drop termination | 23.0 % | 6.3 % |
| middle segment jerk max p50 / p90 (rad/s³) | 9057 / 19132 | 215 / 1488 |
| time to seat p50 / p90 (s, from the episode start) | 3.42 / 5.50 | 5.18 / 6.29 |
| cuRobo plan failures (% of planned) | – | 6.3 % (78 / 1236) |
| plan failures, in-hand 0–15° | – | 3.6 % (15 / 411) |
| plan failures, in-hand 15–30° | – | 4.9 % (10 / 206) |
| plan failures, in-hand 30–60° | – | 9.5 % (35 / 370) |
| plan failures, in-hand 60–° | – | 7.2 % (18 / 249) |
| cuRobo path completed (of handed off) | – | 92.6 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 76.2 % |
| insertion success from REACHED | – | 80.7 % |

**hybrid** plan failures by reason: goal collision 37 (47 % of failures, 3.0 % of planned), goal floor margin 21 (27 % of failures, 1.7 % of planned), path (trajopt) 11 (14 % of failures, 0.9 % of planned), IK impossible 9 (12 % of failures, 0.7 % of planned)

Sources: all-RL = `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`; hybrid = `experiments/day_1207/J_medium/e2e/ft16500_s*.pt`


### small

256 envs × seeds 42 / 7 / 123 / 1001 / 2002

| metric | all-RL | hybrid |
|---|---|---|
| **seated, 5-seed mean** (per seed) | **45.8 %** (50.0 / 48.8 / 41.0 / 43.0 / 46.1) | **47.3 %** (52.7 / 47.3 / 45.7 / 42.6 / 48.0) |
| hand-off reached | 73.2 % | 88.6 % |
| seated, in-hand 0–15° at the hand-off | 94.4 % (n 252) | 90.3 % (n 257) |
| seated, in-hand 15–30° at the hand-off | 88.9 % (n 189) | 83.7 % (n 190) |
| seated, in-hand 30–60° at the hand-off | 57.7 % (n 189) | 54.1 % (n 290) |
| seated, in-hand 60–° at the hand-off | 23.1 % (n 307) | 14.4 % (n 397) |
| drop termination | 16.6 % | 14.1 % |
| middle segment jerk max p50 / p90 (rad/s³) | 8833 / 15976 | 253 / 377 |
| time to seat p50 / p90 (s, from the episode start) | 5.38 / 8.05 | 5.28 / 8.25 |
| cuRobo plan failures (% of planned) | – | 6.1 % (69 / 1133) |
| plan failures, in-hand 0–15° | – | 6.6 % (17 / 257) |
| plan failures, in-hand 15–30° | – | 5.3 % (10 / 190) |
| plan failures, in-hand 30–60° | – | 12.4 % (36 / 290) |
| plan failures, in-hand 60–° | – | 1.5 % (6 / 396) |
| cuRobo path completed (of handed off) | – | 91.4 % |
| REACHED: held, tilt < 10°, xy < 4 mm, z ± 1 cm (of handed off) | – | 81.5 % |
| insertion success from REACHED | – | 65.2 % |

**hybrid** plan failures by reason: goal collision 35 (51 % of failures, 3.1 % of planned), path (trajopt) 14 (20 % of failures, 1.2 % of planned), goal floor margin 12 (17 % of failures, 1.1 % of planned), IK impossible 8 (12 % of failures, 0.7 % of planned)

Sources: all-RL = `experiments/day_1208/R_small/e2e/r18800_s*.pt`; hybrid = `experiments/day_1208/FI_hybrid/e2e/i17500_s*.pt`


Reports: `2026-12-07_S_grasp.md`, `2026-12-08_U_medium.md`, `2026-12-08_U_large.md`, `2026-12-08_R_small.md`, `2026-12-08_FI_rlonly.md`, `2026-12-08_FI_hybrid.md`; log `experiments/day_1208/queue.log`.
