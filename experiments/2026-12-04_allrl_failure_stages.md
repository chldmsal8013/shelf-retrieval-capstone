# All-RL failures by stage, large / medium / small (2026-12-04)

User item 5 (12-03 plan): table only. Script `experiments/day_1206/diag_allrl.py` (class definitions in its docstring).

### 전체 RL 실패 단계별 분류 (5 seeds × 256 envs = 1280 episodes per gear; % of all episodes, (% of failures))

| gear | seated | 집기 실패 | 옮기는 중 낙하 | 세우기 실패 | 삽입 실패 | 시간 초과 | 가장 큰 단계 |
|---|---|---|---|---|---|---|---|
| large | 45.0 % | 5.3 % (10 %) | 7.3 % (13 %) | 0.5 % (1 %) | 39.8 % (72 %) | 2.0 % (4 %) | **삽입 실패** |
| medium | 37.4 % | 12.1 % (19 %) | 17.4 % (28 %) | 0.3 % (0 %) | 31.6 % (50 %) | 1.2 % (2 %) | **삽입 실패** |
| small | 29.3 % | 23.0 % (33 %) | 7.2 % (10 %) | 1.1 % (2 %) | 23.9 % (34 %) | 15.5 % (22 %) | **삽입 실패** |

| gear | lifted | handed off | Reorient success of handed off | seated: after Reorient success / after budget hand-over | 삽입 실패 split: after Reorient success / after budget | 삽입 실패 split: dropped / time-out |
|---|---|---|---|---|---|---|
| large | 94.4 % | 86.0 % | 4.7 % | 17.3 % / 54.8 % | 3.4 / 36.5 % | 11.1 / 28.8 % |
| medium | 87.0 % | 69.8 % | 75.1 % | 70.6 % / 2.4 % | 15.4 / 16.2 % | 9.0 / 22.6 % |
| small | 76.4 % | 57.4 % | 8.6 % | 66.7 % / 53.9 % | 1.6 / 22.3 % | 13.8 / 10.2 % |

Sources: large `experiments/hybrid_ft/e2e/rlonly_s*.pt`, medium `experiments/hybrid_medium/e2e/rlonly_s*.pt`, small `experiments/hybrid_small/e2e/rlonly_s*.pt`. Classes in pipeline order, one per failed episode (see diag_allrl.py).
