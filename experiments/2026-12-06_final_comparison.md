# Final comparison (12-06): all-RL vs cuRobo hybrid, per gear (2026-12-06)

Results adopted by the 12-06 queue (B: fixed planner V2_V1FIRST for medium / small; E: insertion fine-tunes; D5: all-RL fine-tune of the largest failure stage). A result replaced the 12-03 one only if its 5-seed mean was higher. 256 envs × seeds 42 / 7 / 123 / 1001 / 2002, 12 s episodes. The 12-03 table (`2026-12-03_final_comparison.md`) is unchanged.

**계획기: large는 v1-first, medium/small은 v2 (B에서 v1-first가 더 나빠서 유지)** — planner: large v2 + V2_V1FIRST=1; medium / small v2 (B: v1-first medium 53.7 vs 55.8 %, small 28.7 vs 31.2 %, so v2 kept; `2026-12-03_B_planner_v1first.md`).

**확인용 시드 (1001 / 2002) 평균, 하이브리드 삽입 fine-tune (E) 전 → 후** — checkpoints were chosen on 42 / 7 / 123, so the 1001 / 2002 mean alone is the selection-free check:

- large (model_9200 → E_large model_12500): 확인용 시드 54.7 → 56.6 %, **확인용 시드에서도 상승** (+1.9).
- medium (model_12000 → E_medium model_15350): 확인용 시드 54.3 → 57.2 %, **확인용 시드에서도 상승** (+2.9).
- small (model_12350 → E_small_b model_14750): 확인용 시드 29.9 → 29.9 %, **변화 없음** (the +0.5 point 5-seed gain comes from the selection seeds).
- 전체 RL large (model_5700 → D5 model_8000): 확인용 시드 43.2 → 45.1 %, **확인용 시드에서도 상승** (+2.0; 5-seed 45.0 → 46.7 %). <!-- extra-1204 -->

| gear | method | **seated, 5-seed mean** | 12-03 value | per seed (42 / 7 / 123 / 1001 / 2002) | drop | seated by in-hand at the hand-off 0–15° / 15–30° / 30–60° / 60°+ | middle-segment jerk max p50 (rad/s³) | time to seat p50 / p90 (s) | cuRobo plan failures |
|---|---|---|---|---|---|---|---|---|---|
| large | all-RL | **53.9 %** (changed) | 45.0 % | 53.1 / 61.3 / 52.0 / 46.5 / 56.6 | 14.7 % | 86.1 / 75.0 / 34.7 / 18.0 % | 7325 | 5.96 / 7.16 | – |
| large | hybrid | **57.3 %** (changed) | 55.7 % | 57.8 / 60.9 / 54.7 / 57.0 / 56.2 | 5.4 % | 82.7 / 76.2 / 33.8 / 5.7 % | 85 | 7.12 / 8.04 | 6.8 % |
| medium | all-RL | **44.6 %** (changed) | 37.4 % | 46.1 / 50.4 / 41.4 / 40.2 / 44.9 | 23.0 % | 81.2 / 75.9 / 73.3 / 27.8 % | 9057 | 3.42 / 5.50 | – |
| medium | hybrid | **58.3 %** (changed) | 55.8 % | 61.3 / 58.6 / 57.0 / 57.4 / 57.0 | 6.4 % | 84.5 / 75.5 / 59.3 / 8.6 % | 216 | 5.24 / 6.28 | 6.2 % |
| small | all-RL | **29.3 %** | 29.3 % | 30.9 / 32.8 / 27.7 / 27.3 / 27.7 | 18.5 % | 84.4 / 65.7 / 48.8 / 24.7 % | 15696 | 6.02 / 9.37 | – |
| small | hybrid | **31.7 %** (changed) | 31.2 % | 31.2 / 35.9 / 31.6 / 28.5 / 31.2 | 15.2 % | 70.9 / 68.2 / 38.9 / 13.8 % | 246 | 5.76 / 9.45 | 11.1 % |

<!-- extra-1204 sweep start -->
## 놓기 규칙 스윕 (G, 평가만)

**최종 표의 기준 규칙은 기존 10° / 0.326 그대로 유지.** 규칙 완화 시 두 방식 모두 상승, 차이는 유지 (하이브리드 − 전체 RL: +10.0 ~ +11.4 %p, 6 조건).

자동 놓기: 축에서 4 mm 이내, root z ∈ [하한, 0.340], 기울기 < 한계. 하한 0.326 / 0.318 × 기울기 한계 10 / 15 / 20°만 바꾸고 나머지는 그대로. Large만, 모델은 스윕 당시 기준인 전체 RL model_5700 (D5 이전) / 하이브리드 model_9200 (E_large 이전, v1-first) — 위 표의 채택 모델과 다르므로 위 표의 숫자와 직접 비교하지 않음. 256 envs × seeds 42 / 7 / 123 / 1001 / 2002. 상세 (놓은 뒤 실패 유형 등): `experiments/*_release_sweep.md`.

| 기울기 한계 / z 하한 | 전체 RL (model_5700) | 하이브리드 (model_9200) | 차이 (%p) |
|---|---|---|---|
| 10° / 0.326 (기준 규칙) | 45.0 % | 55.7 % | +10.7 |
| 15° / 0.326 | 49.8 % | 61.2 % | +11.4 |
| 20° / 0.326 | 51.6 % | 62.0 % | +10.4 |
| 10° / 0.318 | 46.7 % | 56.7 % | +10.0 |
| 15° / 0.318 | 50.4 % | 61.8 % | +11.4 |
| 20° / 0.318 | 51.6 % | 62.4 % | +10.9 |

### 채택 모델 기준 (20° / 0.326)

10° / 0.326 = 위 최종 표의 값 (같은 모델). 위 표 본문은 바뀌지 않음.

| gear | method | model | 10° / 0.326 (최종 표) | **20° / 0.326** | Δ |
|---|---|---|---|---|---|
| large | 전체 RL | `2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt` | 53.9 % | **57.9 %** | +4.0 |
| large | 하이브리드 | `2026-12-04_02-58-33_insert_e_E_large/model_12500.pt` | 57.3 % | **61.6 %** | +4.2 |
| medium | 전체 RL | `2026-12-06_00-46-59_insert_tiltcomp_medium/model_12500.pt` | 44.6 % | **45.2 %** | +0.5 |
| medium | 하이브리드 | `2026-12-04_07-41-39_insert_e_E_medium/model_15350.pt` | 58.3 % | **58.6 %** | +0.3 |
| small | 전체 RL | `2026-12-03_00-04-25_insert_small/model_9000.pt` | 29.3 % | **29.8 %** | +0.5 |
| small | 하이브리드 | `2026-12-03_22-47-28_insert_e_E_small_b/model_14750.pt` | 31.7 % | **31.7 %** | +0.0 |

하이브리드 − 전체 RL (%p), 10° → 20°: large +3.4 → +3.7, medium +13.7 → +13.4, small +2.4 → +1.9.

**상태:** 완료 (12-06 10:46)

<!-- extra-1204 sweep end -->

## Models

- **large, all-RL:** insertion replaced by `logs/rsl_rl/shelf_retrieval_ur5/2026-12-05_15-33-19_insert_tiltcomp_large/model_12000.pt` (D5 / H / I); results `experiments/day_1206/H/e2e/ft12000_s*.pt`.
- **large, hybrid:** planner v2 + V2_V1FIRST=1, insertion `logs/rsl_rl/shelf_retrieval_ur5/2026-12-04_02-58-33_insert_e_E_large/model_12500.pt`; results `experiments/day_1206/E_large/e2e/ft12500_s*.pt`.
- **medium, all-RL:** insertion replaced by `logs/rsl_rl/shelf_retrieval_ur5/2026-12-06_00-46-59_insert_tiltcomp_medium/model_12500.pt` (D5 / H / I); results `experiments/day_1206/I/medium/e2e/ft12500_s*.pt`.
- **medium, hybrid:** planner v2, insertion `logs/rsl_rl/shelf_retrieval_ur5/2026-12-04_07-41-39_insert_e_E_medium/model_15350.pt`; results `experiments/day_1206/E_medium/e2e/ft15350_s*.pt`.
- **small, all-RL:** as 12-03; results `experiments/hybrid_small/e2e/rlonly_s*.pt`.
- **small, hybrid:** planner v2, insertion `logs/rsl_rl/shelf_retrieval_ur5/2026-12-03_22-47-28_insert_e_E_small_b/model_14750.pt`; results `experiments/day_1206/E_small_b/e2e/ft14750_s*.pt`.

Reports of the 12-06 queue: `experiments/*_B_planner_v1first.md`, `*_E_small.md`, `*_E_large.md`, `*_E_medium.md`, `*_allrl_failure_stages.md`, `*_D5_allrl_large_insert_ft.md`, `*_release_sweep.md`, `*_H_tiltcomp_large.md`, `*_I_tiltcomp_gears.md` (if run); log `experiments/day_1206/queue.log`.

Definitions as the 12-03 table (seated at any step; drop termination; middle segment = cuRobo path + settle or Reorient; time to seat from the episode start).
