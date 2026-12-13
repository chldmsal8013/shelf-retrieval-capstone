# Final comparison (12-07): all-RL vs cuRobo hybrid, per gear (2026-12-07)

**12-07 queue (user request 12-06):** TiltComp progress rewards on the hybrid insertion (J-large, J-medium, J-small) and on the small all-RL insertion (I-small); adopted only if the 5-seed mean is higher. The previous-value column is the 12-06 table (`2026-12-06_final_comparison.md`, unchanged). Reports `experiments/2026-12-07_*.md`, log `experiments/day_1207/queue.log`.

Results adopted by the 12-06 queue (B: fixed planner V2_V1FIRST for medium / small; E: insertion fine-tunes; D5: all-RL fine-tune of the largest failure stage). A result replaced the 12-03 one only if its 5-seed mean was higher. 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, 12 s episodes. The 12-03 table (`2026-12-03_final_comparison.md`) is unchanged.

**계획기: large는 v1-first, medium/small은 v2 (B에서 v1-first가 더 나빠서 유지)** — planner: large v2 + V2_V1FIRST=1; medium / small v2 (B: v1-first medium 53.7 vs 55.8 %, small 28.7 vs 31.2 %, so v2 kept; `2026-12-03_B_planner_v1first.md`).

**확인용 시드 (1001 / 2002) 평균, 하이브리드 삽입 fine-tune (E) 전 → 후** — checkpoints were chosen on 42 / 7 / 123, so the 1001 / 2002 mean alone is the selection-free check:

- large (model_9200 → E_large model_12500): 확인용 시드 54.7 → 56.6 %, **확인용 시드에서도 상승** (+1.9).
- medium (model_12000 → E_medium model_15350): 확인용 시드 54.3 → 57.2 %, **확인용 시드에서도 상승** (+2.9).
- small (model_12350 → E_small_b model_14750): 확인용 시드 29.9 → 29.9 %, **변화 없음** (the +0.5 point 5-seed gain comes from the selection seeds).

| gear | method | **seated, 5-seed mean** | 12-06 value | per seed (42 / 7 / 123 / 1001 / 2002) | drop | seated by in-hand at the hand-off 0–15° / 15–30° / 30–60° / 60°+ | middle-segment jerk max p50 (rad/s³) | time to seat p50 / p90 (s) | cuRobo plan failures |
|---|---|---|---|---|---|---|---|---|---|
| large | all-RL | **53.9 %** | 53.9 % | 53.1 / 61.3 / 52.0 / 46.5 / 56.6 | 14.7 % | 86.1 / 75.0 / 34.7 / 18.0 % | 7325 | 5.96 / 7.16 | – |
| large | hybrid | **57.3 %** | 57.3 % | 57.8 / 60.9 / 54.7 / 57.0 / 56.2 | 5.4 % | 82.7 / 76.2 / 33.8 / 5.7 % | 85 | 7.12 / 8.04 | 6.8 % |
| medium | all-RL | **44.6 %** | 44.6 % | 46.1 / 50.4 / 41.4 / 40.2 / 44.9 | 23.0 % | 81.2 / 75.9 / 73.3 / 27.8 % | 9057 | 3.42 / 5.50 | – |
| medium | hybrid | **59.7 %** (changed) | 58.3 % | 60.2 / 62.5 / 59.8 / 58.2 / 57.8 | 6.3 % | 84.7 / 77.7 / 61.6 / 11.2 % | 215 | 5.18 / 6.29 | 6.3 % |
| small | all-RL | **33.3 %** (changed) | 29.3 % | 34.0 / 33.6 / 31.6 / 33.2 / 34.0 | 25.1 % | 79.2 / 52.1 / 48.5 / 11.5 % | 15776 | 5.60 / 8.88 | – |
| small | hybrid | **43.5 %** (changed) | 31.7 % | 49.6 / 43.4 / 40.6 / 37.9 / 46.1 | 13.4 % | 83.7 / 75.8 / 50.7 / 12.2 % | 252 | 5.30 / 8.30 | 6.3 % |

## Models

- **large, all-RL:** insertion replaced by `logs/rsl_rl/shelf_retrieval_ur5/2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt` (D5 / H / I); results `experiments/day_1206/H/e2e/ft12000_s*.pt`.
- **large, hybrid:** planner v2 + V2_V1FIRST=1, insertion `logs/rsl_rl/shelf_retrieval_ur5/2026-12-04_02-58-33_insert_e_E_large/model_12500.pt`; results `experiments/day_1206/E_large/e2e/ft12500_s*.pt`.
- **medium, all-RL:** insertion replaced by `logs/rsl_rl/shelf_retrieval_ur5/2026-12-06_00-46-59_insert_tiltcomp_medium/model_12500.pt` (D5 / H / I); results `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`.
- **medium, hybrid:** planner v2, insertion `logs/rsl_rl/shelf_retrieval_ur5/2026-12-06_21-48-10_insert_tc7_J_medium/model_16500.pt`; results `experiments/day_1207/J_medium/e2e/ft16500_s*.pt`.
- **small, all-RL:** insertion replaced by `logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_00-04-25_insert_small/model_9000.pt` (D5 / H / I); results `experiments/day_1207/S_grasp/e2e/rlonly_c9000_s*.pt`.
- **small, hybrid:** planner v2, insertion `logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_22-47-28_insert_e_E_small_b/model_14750.pt`; results `experiments/day_1207/S_grasp/e2e/hybrid_c9000_s*.pt`.

Reports of the 12-06 queue: `experiments/*_B_planner_v1first.md`, `*_E_small.md`, `*_E_large.md`, `*_E_medium.md`, `*_allrl_failure_stages.md`, `*_D5_allrl_large_insert_ft.md`, `*_release_sweep.md`, `*_H_tiltcomp_large.md`, `*_I_tiltcomp_gears.md` (if run); log `experiments/day_1206/queue.log`.

Definitions as the 12-03 table (seated at any step; drop termination; middle segment = cuRobo path + settle or Reorient; time to seat from the episode start).

## 12-07 queue stages (user request 12-06)

| stage | gear / method | status | 5-seed mean before → best | 확인용 시드 (1001 / 2002) before → best |
|---|---|---|---|---|
| J_large | large hybrid | not adopted (효과 없음): 1위 model_12500 은 이 run의 첫 체크포인트(시작 모델에서 업데이트 1회, 가중치 차이 최대 0.0007)라 채택 안 함; 실제 학습 체크포인트는 e2e 42/7/123 51.0–56.0 % (기존 57.3 %) | 57.3 → 57.7 % | 56.6 → 58.0 % |
| J_medium | medium hybrid | adopted: model_16500 5 seeds 59.69 % > current 58.28 % | 58.3 → 59.7 % | 57.2 → 58.0 % |
| I_small | small all-RL | not adopted: model_11000 5 seeds 27.42 % <= current 29.3 % | 29.3 → 27.4 % | 27.5 → 25.6 % |
| J_small | small hybrid | 생략: 하이브리드에는 기울기 보정 효과 없음으로 생략 (사용자 결정 12-07; J-medium: adopted: model_16500 5 seeds 59.69 % > current 58.28 %) | – → – % | – → – % |

Rule: chosen on 42 / 7 / 123, confirmed on 1001 / 2002, adopted only if the 5-seed mean is higher; a run's first checkpoint (= the start model after one update) is not a candidate (J-large: recorded as 효과 없음, 채택 안 함). Stage reports: `experiments/2026-12-07_<stage>.md`.

**S-grasp (small carry fine-tune for a straight grasp):** hybrid: adopted carry model_9000, 5 seeds 43.52 % > 31.72 %
rlonly: adopted carry model_9000, 5 seeds 33.28 % > 29.3 %
(평가는 사용자 요청으로 15:30 이후까지 끝까지 진행)

- hybrid: carry model_9000; 5 seeds 31.7 → 43.5 %, 확인용 시드 29.9 → 42.0 %, handed off with ≥ 60° in hand 40.7 → 34.7 % (adopted)
- rlonly: carry model_9000; 5 seeds 29.3 → 33.3 %, 확인용 시드 27.5 → 33.6 %, handed off with ≥ 60° in hand 34.7 → 32.3 % (adopted)

**3개 연속 관련 작업 (전체 RL 3개 평가, 옆 기어를 피하는 집기):** 하지 않음 (사용자 결정 12-07).

**All-RL three-gear demo:** 미실행.

