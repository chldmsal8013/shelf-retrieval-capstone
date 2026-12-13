# 11/30 발표 PPT 구성안: medium 삽입 해결 → 3축 base → 크기별 carry → all-RL 삽입

작성 11-29. 근거 문서: `experiments/SUMMARY.md`, `experiments/2026-11-04_place_reward_draft.txt`(노트 섹션 45~95), `experiments/2026-11-26_*` ~ `2026-11-28_*.md`, `final_videos/*/README.md`.
범위: medium gear place task에서 삽입 0%를 진단한 시점(11-12)부터 현재(11-29)까지, 시간 순서.

표기 규칙
- **[RL]** 학습된 정책, **[스크립트]** IK/규칙 기반 코드, **[규칙]** 환경에 들어간 고정 규칙(예: 자동 release). 슬라이드마다 "RL/스크립트 경계" 줄로 나눠 적음.
- 성공률은 별도 표기가 없으면 256 envs, deterministic 정책, 여러 seed 평균.
- "찍어야 함" = 아직 없는 자료, 발표 전에 만들어야 함.
- GPU PhysX가 비결정적이라 같은 체크포인트·seed라도 실행마다 최대 ~5%p 차이남. 5%p 미만 차이는 노이즈로 말할 것.

---

## 1. 표지 / 이번 발표 범위

- **핵심 메시지:** 삽입 0%에서 출발해 크기별 삽입 100%까지 왔고, 지금 병목은 집기(grasp)와 carry가 남기는 손 안의 기울기다.
- **본문 (전체 흐름 한 장):**
  - 작업: shelf 1 바닥의 gear 집기 → shelf 2로 carry → 축(axle)에 삽입. UR5 + Robotiq 2F-85, Isaac Lab, PPO(rsl_rl).
  - 파이프라인 3단계: ① 집기+carry ② bridge(gear 축을 수직으로 세워 peg 위 0.48 m로) ③ 삽입.
  - 현재 최고 end-to-end: large **58.1%** (CarryFix3 model_8800 + bridge + 스크립트 삽입, 3축 base, 5 seed), medium 35.5%, small 24.5%.
  - 12/7 목표: RL-only vs cuRobo 이동 하이브리드를 gear 3개 단독 + 3개 순서대로로 비교.
- **넣을 자료:** `final_videos/2026-11-25_pipeline/6_headline_env69_s42.mp4` (medium 전체 파이프라인 성공 장면). 파이프라인 3단계 블록 다이어그램은 찍어야 함(그림 직접 제작).
- **RL/스크립트 경계:** ① [RL] ② [스크립트] ③ [스크립트] 또는 [RL]. 이 경계가 슬라이드마다 어떻게 바뀌는지가 발표의 축이다.

## 2. 타임라인 한 장 요약

- **핵심 메시지:** 2주 동안 "삽입 → 크기 확장 → carry 수정 → all-RL" 순서로 병목을 옮겨 왔다.
- **본문 (표):**

| 날짜 | 한 일 | 핵심 숫자 |
|---|---|---|
| 11-12~16 | low-start 진단 환경, 축 교체, action 0 수정 | 삽입 0% 원인 3개 분리 |
| 11-17~24 | release 실험 → 자동 release | **model_325 98.4 / 97.7 / 98.0%** |
| 11-24~25 | 실제 carry와 연결, 스크립트 bridge | medium end-to-end 7.8% → **21.9 / 22.7%** |
| 11-25~26 | 3축 base, large / small 삽입 | **model_3200 100%**, **model_200 100%** |
| 11-26 | medium 집기 정책을 large/small에 이식 | 21.9 / **1.6 / 0.8%** |
| 11-26~27 | CarryFix (large / medium / small) | **46.6 / 35.5 / 24.5%** |
| 11-27~28 | 선반 진단, 삽입 강건성, reset 버그, CarryFix2/3, cuRobo 준비 | CarryFix3 **56.0%** (held-out 55.1%) |
| 11-28~29 | all-RL 삽입(hand-off에서 바로 RL) | **14.3%** vs 스크립트 **58.1%**; V1 진행 중 |

- **넣을 자료:** 표만. (선택) 위 숫자로 막대그래프를 만들어야 함.
- **RL/스크립트 경계:** 표에 열 하나("삽입: RL / 스크립트")를 추가해서 보여줄 것.

---

## 3. Medium 삽입이 0%였던 이유 ①: 축이 물리적으로 못 들어가는 형상

- **핵심 메시지:** 정책 문제 이전에 원래 축으로는 스크립트로도 못 꽂는다.
- **본문 (표, 스크립트 closed-loop IK, 정책 없음, 63 envs):**

| 축 | 꽂힘 | 이유 |
|---|---|---|
| Factory medium 축 (r 4.75 mm, 반경 틈 **0.25 mm**) | 0~1/63 | 0.25 mm 이내 정렬이 필요한데 팔은 1~3 mm 오차 |
| 가는 축(r 3.25 mm) + 5 mm 원뿔 끝 | 6/63 | 손가락 끝(EE 아래 3.2 cm)이 판에 먼저 닿음 |
| + 축 2 cm 높임, gear가 ~8 mm 걸린 뒤 개방 | 61/63 | 손가락이 판에 닿기 전에 gear가 걸림 |
| 학습 설정(+ release 보상) | **62/63** | |

  - 추가 측정(11-17): 모따기 축의 포착 반경은 ~3 mm. 3 mm 어긋남 61/63, 5 mm에서는 0/63(gear가 뒤집힘). 4 mm release 조건은 너무 엄격하지 않다.
- **넣을 자료:** `final_videos/place_lowstart_1116/3_scripted_insertion_closeup_6s.mp4` (새 축에서 스크립트 삽입). 원래 축 실패 장면은 large 축 영상으로 대체 가능: `final_videos/large_dev/1_FAIL_scripted_origLargeAxle_d9.5h20_rel0.333_seed1.mp4` vs `2_SUCCESS_scripted_3axleChamferAxle_d6.5_rel0.333_seed1.mp4`.
- **RL/스크립트 경계:** 이 슬라이드는 전부 [스크립트]. 형상이 가능한지만 검사.

## 4. Medium 삽입이 0%였던 이유 ②: action 0의 의미, 주차장이 된 보상

- **핵심 메시지:** action 0이 "shelf 1로 돌아가라"였고, 붙잡기 보상이 있는 곳마다 정책이 gear를 들고 멈췄다.
- **본문:**
  - low-start 진단 환경: gear를 손에 쥔 채 peg 바로 위에서 시작. 삽입 마지막 단계만 남김.
  - **action 0 = shelf 1:** 팔 action은 기본 자세 기준 상대 목표였고, 기본 자세의 EE가 shelf 1 안(0.75, 0, 0.30). peg 위에 머물려면 큰 action(~+1.5 rad)을 계속 내야 해서 매번 shelf 1로 끌려감. 기본 자세를 peg 위로 바꾸자 drop ~100% → 0%.
  - **붙잡기 보상 = 주차장:** 보상을 한 곳에서 끄면 정책은 아직 보상이 나오는 다른 곳에서 gear를 들고 멈춤. 다시 올라감(z 0.66~0.74) / 8~41 cm 떨어져 hover / shelf 1로 되돌아감. 6가지 변형 모두 삽입 0.
  - **기울어진 hover:** 하강 보상이 높이·기울기와 무관하게 줘서 z 0.55, 그리퍼 120° 기울인 채 hover. 기울기 계수를 넣자 z 0.41, 78°에서 다시 멈춤(이전 정책의 습관). 처음부터 학습하면 13°까지 수직으로 내려옴.
- **넣을 자료:** `final_videos/place_lowstart_1116/1_defaultpose_before_after_SIDEBYSIDE.mp4` (기본 자세 수정 전후), `final_videos/place_lowstart_1116/2_tilt_scratch299_vs_continued549_SIDEBYSIDE.mp4` (습관 vs 처음부터).
- **RL/스크립트 경계:** 삽입 단계 전체 [RL]. gripper도 이때는 정책이 직접 열고 닫음.

## 5. Medium 해결: action recentring + 자동 release → model_325 98%

- **핵심 메시지:** 정책에게 "언제 놓을지"를 학습시키는 대신, 정렬되면 자동으로 열리게 바꾸자 98%가 됐다.
- **본문 (표, 노트 섹션 83~88, normal start, deterministic):**

| 단계 | 바꾼 것 | 결과 |
|---|---|---|
| 83 | action 기준을 "수직 삽입 직전 자세"로 recentring | 40~44%이지만 **step 0에 바로 놓음**(carry 안 함) |
| 84 | 처음 30 step release 금지(grace) | 41~44%; grace가 끝나는 순간 7 mm 어긋난 채 놓음 |
| 85 | 축 4 mm 안에서만 release 허용 | **hover 함정 재발**(정렬돼도 안 놓음) |
| 86 | grace 30 → 18 | 32~41%; 여전히 자세와 무관하게 고정 시점에 놓음 |
| **87** | **자동 release:** grace 18 이후 xy < 4 mm, gear z 0.326~0.340, tilt < 10°면 자동 개방(정책 출력 무시) | 74% (band start 포함) / **normal start 81~91%** |
| 88 | 300 it 더 학습 | **model_325: 98.4 / 97.7 / 98.0%** (seed 42/7/123), drop 0~0.4% |

  - 원인 요약: 정책이 release를 직접 배우면 "자세와 무관하게 고정된 시점"에 놓거나(83/84/86), 조건을 걸면 아예 안 놓았다(85).
  - 안정화: checkpoint마다 21~98%로 흔들림 → init std 0.3 + entropy 0.001이면 안정(model_550 100/100/100%). 다만 hand-off 자세 변화에 약해서 파이프라인은 model_325 유지.
- **넣을 자료:** `final_videos/2026-11-25_pipeline/3c_instant_drop_lowrecentre_model299_env0_s42.mp4` (83: 바로 놓음), `3a_hover_trap_lowgate4_model299_env0_s42.mp4` (85: hover 함정), `4_model325_centred_env2_s42.mp4`, `4_model325_20mm_off_env0_s42.mp4` (최종). 모두 `final_videos/2026-11-25_pipeline/`. 단계별 성공률 그래프는 찍어야 함(위 표 숫자로).
- **RL/스크립트 경계:** 팔 움직임 [RL], gripper 개방 [규칙: 자동 release]. 이후 모든 삽입 정책이 이 경계를 그대로 씀.

## 6. 실제 carry와 연결: 7.8% → 스크립트 bridge로 21.9%

- **핵심 메시지:** 98% 삽입 정책도 실제 hand-off 자세에서는 거의 실패한다. gear를 수직으로 세워주는 bridge가 필요했다.
- **본문:**
  - carry 정책(model_3924 → 이후 model_4123)이 peg 3 cm 안에 오면 hand-off.
  - 바로 넘기면 0%: hand-off 때 gear z ~0.71, tilt ~70°로 model_325의 시작 분포(z 0.46~0.55, 0~20°) 밖.
  - 60-step 관절 bridge 후 model_325: **7.8%**. 손 안 각도별 0~15° 14/17, 30~60° 0/27, 60~90° 0/26.
  - 스크립트 bridge(관절 이동 60 step + IK 90 step으로 gear 축을 수직으로, peg 위 0.48 m) + 스크립트 삽입: **21.9 / 22.7%**. 30°+ 구간 0~2 → 18~20개.
  - 같은 bridge 뒤 model_325는 오히려 7.8~8.2%(frame shift로 분포 밖).
- **넣을 자료:** `final_videos/2026-11-25_pipeline/5_carry_model4123_env17_s42.mp4` (carry), `final_videos/2026-11-25_pipeline/6_headline_env69_s42_closeup.mp4` (bridge + 스크립트 삽입), `final_videos/place_lowstart_1116/6_final_pick_carry_then_scripted_insert.mp4`.
- **RL/스크립트 경계:** 집기+carry [RL, model_4123] → bridge [스크립트] → 삽입 [스크립트] (RL model_325는 7.8%로 탈락).

---

## 7. 3축 base 설계

- **핵심 메시지:** gear 3개를 한 base에 꽂을 수 있게 축을 측정해서 같은 가는 모따기 축으로 통일했다.
- **본문:**
  - **bore 실측:** Factory gear 3개(large/medium/small) 모두 bore 반경 5.0 mm, gear 두께 구간(root 위 5~30 mm)도 같음. 바깥 반경 31 / 21 / 11 mm. 그래서 축 하나로 셋 다 맞음.
  - **축 통일:** 원래 Factory 축(r 4.75 mm, 높이 20 mm, 틈 0.25 mm)은 평평하게 지우고, 3개 모두 가는 모따기 축(r 3.25 mm, 5 mm 원뿔로 r 1.5 mm, 높이 45 mm)으로 교체. medium/large 스크립트 삽입 62~63/63.
  - **배치:** base를 90° 돌려(yaw 0) 축 3개가 world x 방향(선반 앞면과 나란히)으로 놓이게 함. large(−x) / medium / small(+x), medium 축이 (0, 0.62). 이전 single-axle large base는 yaw −90이었음.
  - **톱니 간격:** Factory 간격은 톱니가 1.5 mm 겹치는 맞물림 배치. 간격을 5 mm씩 넓혀 large −55.5 / small +35.5 mm(medium 기준) → 톱니 사이 3.5 mm. 이웃 gear를 건드리지 않음.
  - 확인: medium model_325를 새 base에 그대로 쓰면 96.1 / 96.1%.
- **넣을 자료:** base 정면 렌더 이미지(축 3개 + gear 3개 꽂힌 상태)는 찍어야 함. `final_videos/small_dev/4_FINAL_policy_small4.9g_model200_normalStart_seed1.mp4`는 정면 시점이라 3축이 보임.
- **RL/스크립트 경계:** 해당 없음(asset 설계, `scripts/make_gear_base_3axle_chamfer.py`). 검증은 [스크립트] 삽입.

## 8. Large 3축 삽입: model_3200 100%

- **핵심 메시지:** medium 레시피를 그대로 옮기니 large는 3 seed 모두 100%.
- **본문:**
  - 환경 `Place-LowStart-Large-3Axle-V0`: medium과 같은 보상, 관측, recentring, 자동 release(grace 18, 4 mm, band 0.326~0.340, tilt 10°). gear 26 g, 목표 = large 축.
  - **model_3200: 100.0 / 100.0 / 100.0%** (seed 42/7/123), drop 0, blowup 0.
  - 학습은 빠르지만(it 200에 100%) checkpoint마다 5~100%로 흔들림 → 평가로 골라야 함(model_3300은 10.9%).
  - 남은 실패 유형(다른 checkpoint): gear가 손가락 안에서 25° 기울어짐 / 축 끝에서 튕김.
- **넣을 자료:** `final_videos/large_dev/3c_TRAIN_final_3axleLarge_model3200_seed42.mp4` (4/4 성공), `3a_TRAIN_early_3axleLarge_model100_seed42.mp4` (초기), `3b_TRAIN_collapse_3axleLarge_model3300_seed42.mp4` (붕괴 checkpoint), `4a_FAIL_tiltInGrip_...mp4`, `4b_FAIL_bounceOffTip_...mp4`. 모두 `final_videos/large_dev/`.
- **RL/스크립트 경계:** 팔 [RL], 개방 [규칙: 자동 release]. 시작은 gear를 이미 쥔 low-start 자세(집기/carry 없음).

## 9. Small 3축 삽입: 4.9 g, 0.5초 개방, model_200 100%

- **핵심 메시지:** small은 질량과 개방 속도만 정하면 RL은 바로 100%였다.
- **본문:**
  - **질량 4.9 g을 고른 근거(11-25 스크립트 질량 테스트):** 3 g이면 수직으로 놓아도 손가락이 열리는 순간 넘어짐(4 env 영상 1/4, seed 1~6 모두 2~4개 실패). 4.9 g 즉시 개방은 61/63.
  - **0.5초 개방:** 개방 시 손가락 목표를 0.63 → 0으로 25 step(0.5 s)에 걸쳐 천천히 → 스크립트 63/63. 이 환경에만 적용.
  - **model_200: 100.0 / 100.0 / 100.0%**. 이웃 축에 large/medium이 이미 꽂힌 경우(학습 안 함)도 100%, 이웃 gear를 움직인 경우 0/768.
  - 학습은 반복 blowup(2.1% > 2%)으로 ~930 it에서 자동 중단, 그 전 checkpoint가 최종.
- **넣을 자료:** `final_videos/small_dev/1_FAIL_scripted_small3g_openInstant_rel0.333_seed1.mp4` (3 g 넘어짐), `2_scripted_small4.9g_openInstant_...mp4`, `3_SUCCESS_scripted_small4.9g_openRamp0.5s_...mp4`, `4_FINAL_policy_small4.9g_model200_normalStart_seed1.mp4`. 모두 `final_videos/small_dev/`.
- **RL/스크립트 경계:** 팔 [RL], 개방 [규칙: 자동 release + 0.5 s 개방]. 1~3번 영상은 [스크립트] 삽입.

## 10. 크기별 비교: 삽입은 쉽고, 집기+carry가 어렵다

- **핵심 메시지:** 삽입만 떼면 세 크기 모두 98~100%인데, medium 집기 정책을 large/small에 쓰면 end-to-end가 1.6% / 0.8%로 무너진다.
- **본문 (표):**

| | medium (12 g) | large (26 g) | small (4.9 g) |
|---|---|---|---|
| 삽입만 (low-start RL) | 98% (model_325) | 100% (model_3200) | 100% (model_200) |
| medium 집기 정책(model_4123) + bridge + 스크립트 삽입 | **21.9%** | **1.6%** | **0.8%** |
| 실제로 집음(물리적으로 든 비율) | 85.9% | 86.7% | **34.8%** |
| peg 3 cm 안까지 옴 | 49.6% | 21.1% | 7.0% |
| hand-off 때 손 안 각도 중앙값 | 40° | **80°** | 78° |

  - 질량은 원인이 아님: large/small을 12 g으로 바꿔도 같거나 더 나쁨(0.0%).
  - env의 grasp 판정(97.7% "잡음")은 small에서 오해를 부름. 손가락이 반쯤 닫혀 옆에 있어도 통과.
- **넣을 자료:** `final_videos/pipeline_large_small/pipeline_large_mediumCarry4123_bridge_scriptedInsert_seed42.mp4`, `final_videos/pipeline_large_small/pipeline_small_mediumCarry4123_bridge_scriptedInsert_seed42.mp4`.
- **RL/스크립트 경계:** 1행은 삽입만 [RL]. 2행은 집기+carry [RL] → bridge [스크립트] → 삽입 [스크립트].

## 11. 왜 무너지나: 옆으로 쓸면서 gear를 세워 잡는다

- **핵심 메시지:** 정책은 손가락을 반쯤 닫은 채 1.2 m/s로 옆으로 쓸어 gear 테두리를 치고, 세워진 gear를 잡는다.
- **본문 (model_4123, medium vs large):**
  - 첫 집기 전 바닥에서 5° 이상 넘어짐: 95.3% / 96.5%.
  - 첫 접촉: 안쪽 손가락이 gear 테두리 중간 높이(root 위 17~19 mm)를 침. EE는 gear 위 ~4 cm, 수평 속도 1.1~1.3 m/s, 손가락 0.4(반쯤 닫힘).
  - 결과: medium은 평균 ~40°, large는 ~80° 기운 채 손에 들어오고, 그 각도는 carry 내내 거의 그대로.
  - small(22 mm)은 손가락 사이 여유가 한쪽 7 mm뿐이라 대부분 쳐서 넘어뜨림.
- **넣을 자료:** `final_videos/large_carry_diag/grasp_closeup_medium_model4123_seed42.mp4`, `final_videos/large_carry_diag/grasp_closeup_large_model4123_seed42.mp4`.
- **RL/스크립트 경계:** 집기 [RL]만 분석(진단, 학습 없음).

---

## 12. CarryFix: gear 자세 관측 + 손 안 각도 비용 → 46.6 / 35.5 / 24.5%

- **핵심 메시지:** 정책에게 gear 자세를 보여주고 손 안 각도에 비용을 주자 end-to-end가 large 1.6 → 46.6%로 올랐다. 접근 속도 벌점은 효과 없었다.
- **본문:**
  - 바꾼 것: gear 축 방향 관측(3값, 첫 레이어 0 가중치로 확장), carry 내내 손 안 각도 비용(−2.5 × 각도/90), 집기 직전 접근 속도 벌점(6 cm 안에서 0.3 m/s 초과분 × −5).
  - **결과 (3 seed, end-to-end):** large **46.6%** (model_5700), medium **35.5%** (21.9%에서), small **24.5%** (0.8%에서, 0.5 s 개방).
  - large: 손 안 ≤15°인 hand-off 3% → 48~51%, peg 도달 23% → 65~74%, drop 34% → 14~18%.
  - **실패한 시도: 접근 속도 벌점.** 첫 접촉 때 수평 속도가 오히려 1.1 → 1.9 m/s로 빨라짐. 개선은 더 낮고 넓게 벌린 접근(EE 33 mm, 손가락 0.2)에서 왔고, 이것은 관측 + 손 안 비용 덕분.
  - small은 여전히 99.6% 넘어뜨린 뒤 잡음. 60~90° hand-off(38%)는 2%만 꽂힘.
- **넣을 자료:** `final_videos/large_carry_diag/pipeline_large_carryfix_model5700_bridge_scriptedInsert_seed42.mp4`, `final_videos/small_carry/1_SUCCESS_pipeline_small_carryfix_model6500_envs45-15-41-9_seed42.mp4`, `final_videos/small_carry/2_FAIL_pipeline_small_carryfix_model6500_envs16-7-2-1_seed42.mp4`. medium CarryFix 영상은 없음(찍어야 함).
- **RL/스크립트 경계:** 집기+carry [RL, fine-tune] → bridge [스크립트] → 삽입 [스크립트].

## 13. CarryFix2 → CarryFix3 (large): 51.7% → 56.0%, 벽 벌점 10배는 실패

- **핵심 메시지:** 벽/접근/천장 보상과 벽 벌점 10배로 조금 올랐지만(56.0%), 의도한 "벽으로 끌고 가기"는 줄지 않고 오히려 늘었다.
- **본문 (표, end-to-end, 스크립트 삽입):**

| | CarryFix model_5700 | CarryFix2 model_8200 | CarryFix3 model_8800 |
|---|---|---|---|
| 3 seed (42/7/123, 선택용) | 44.8~46.6% | 51.7% | **56.0%** |
| held-out seed (1001/2002) | | 49.6% | **55.1%** |
| hand-off | 72.0% | 71.5% | **84.8%** |
| 벽 밀기 (집은 것 중) | 80.8% | 77.1% | **88.6%** |
| 집을 때 손 안 각도 중앙값 | 28.4° | 21.6° | 22.6° |

  - CarryFix2: 벽 접촉 비용, 수직 접근 보너스, 천장 비용 추가. 보상이 기존 보상(~230/episode) 대비 너무 작았음(벽 −0.15~−0.21).
  - **실패한 시도: 벽 벌점 10배(−2 → −20, CarryFix3).** 벽 밀기는 77 → 89%로 늘었고, 개선은 hand-off 증가(71 → 85%)에서 옴. held-out +5.5%p, 약 1.8 표준오차.
- **넣을 자료:** CarryFix3 파이프라인 영상은 찍어야 함(model_8800, 3축 base). 체크포인트별 성공률 그래프는 `experiments/carryfix3_large/summary_normal.md`, `experiments/carryfix2_large/summary.md` 숫자로 만들어야 함.
- **RL/스크립트 경계:** 집기+carry [RL] → bridge [스크립트] → 삽입 [스크립트].

---

## 14. 진단 ①: 선반 구조의 직접 영향은 작다

- **핵심 메시지:** 선반이 gear를 쳐서 떨어뜨리는 경우는 실패의 3~18%뿐이다. medium만 천장 앞턱이 눈에 띈다.
- **본문:**
  - 선반 접촉 후 15 step 안에 gear를 잃는 비율: medium 18%, large 14%, small 3%.
  - shelf 1 천장 제거(테스트 전용): medium 37.1 → 43.6%(+6.5%p), large +1.6, small 변화 없음.
  - medium은 shelf 1을 나올 때 35%가 천장 앞턱에 부딪히고, 그 episode는 손 안 각도가 12° → 31°로 커짐.
  - 처음 잃는 위치의 61~74%가 shelf 1 안쪽이나 입구(들어 올린 직후, 나오는 길).
- **넣을 자료:** 천장 앞턱 충돌 장면 영상은 찍어야 함. 표는 `experiments/shelf_diag/analysis.md`에서.
- **RL/스크립트 경계:** CarryFix 정책 [RL] + bridge/삽입 [스크립트], 접촉 monitor만 추가(평가 전용).

## 15. 진단 ②: 벽/구석으로 끌고 가는 전략, 그리고 수직 집기는 이미 가능하다

- **핵심 메시지:** 실패의 가장 큰 몫은 정책이 고른 "벽으로 밀고 잡기"이고, 스크립트 수직 집기는 선반 안 어디서나 0.4~2°로 잡는다.
- **본문:**
  - 세 정책 모두 집기 전에 gear를 ~30 cm 밀어 왼쪽 벽이나 뒤 구석에 붙임(집은 episode의 75~89%).
  - 밀어서 잡은 episode 16~46% vs 벽에 안 닿은 episode 74~84% 꽂힘. 밀지 않았다면 실패의 39~57%가 사라짐(상한).
  - **스크립트 수직 집기(IK, 위에서 바로 내려옴):** spawn 범위 전체에서 손 안 각도 0.4~2°, 256/256 유지, 그리퍼는 천장에서 32 cm 이상, 팔은 22 cm 이상 떨어짐, 벽 접촉 0, IK 실패 0.
  - 결론: 선반 형상이 밀기를 강요하는 게 아님. 정책의 집기 방식 문제.
- **넣을 자료:** 벽으로 미는 장면과 스크립트 수직 집기 장면 모두 영상이 없음(찍어야 함). 2개를 나란히 놓으면 이 슬라이드의 핵심.
- **RL/스크립트 경계:** 밀기 = [RL] 정책의 행동. 수직 집기 = [스크립트] IK.

## 16. 진단 ③: pre-grasp에서 시작해도 50% 근처 (cuRobo 접근의 상한 추정)

- **핵심 메시지:** 스크립트로 gear 10 cm 위까지 데려다줘도 RL 집기 정책은 자기 접근과 같거나 더 나쁘다. cuRobo로 접근만 바꾸면 ~50%가 상한.
- **본문 (3 seed, end-to-end):**

| | 정상 시작 | 스크립트 pre-grasp 시작 | pre-grasp 때 벽 밀기 |
|---|---|---|---|
| CarryFix2 model_8200 | 51.7% | 51.7% | 72.2% |
| CarryFix3 model_8800 | 56.0% | **48.4%** | 92.2% |

  - pre-grasp에서 시작해도 정책은 다시 gear를 벽으로 밀고 잡음.
  - 한계는 "어디서 시작하느냐"가 아니라 "어떻게 잡느냐".
- **넣을 자료:** 표만. (선택) pre-grasp 시작 영상은 찍어야 함.
- **RL/스크립트 경계:** 접근 [스크립트 IK, 50 step] → 집기+carry [RL] → bridge [스크립트] → 삽입 [스크립트].

---

## 17. 삽입 강건성: 스크립트는 45°까지, RL은 10°에서 무너진다 + reset 버그

- **핵심 메시지:** 손 안 기울기에 대해 스크립트 삽입은 45°까지 버티고 RL 삽입은 10°에서 무너진다. 이 실험을 하다 reset 버그를 찾았다.
- **본문 (seated %, seed 42/7 평균, 스크립트 / RL):**

| 조건 | medium (model_325) | large (model_3200) | small (model_200) |
|---|---|---|---|
| 손 안 기울기 0° | 99.2 / 97.5 | 99.6 / 100 | 100 / 100 |
| 10° | 99.2 / **68.0** | 99.6 / **44.5** | 100 / **47.5** |
| 45° | 99.4 / 29.1 | 99.6 / 0.0 | 97.1 / 45.5 |
| 60° | **45.9** / 0.4 | **48.0** / 0.0 | **48.2** / 31.8 |
| 축 위치 오차 3 mm | 87.1 / 63.7 | 98.4 / 94.5 | 99.2 / 54.3 |
| 축 위치 오차 5 mm | 12.5 / 10.9 | 15.2 / 13.9 | 1.2 / 32.6 |

  - RL이 무너지는 이유: gear 자세를 못 보고, action 0이 "그리퍼 수직"이라 기운 gear가 그대로 기운 채 남아 자동 release(tilt < 10°)가 안 열림.
  - 60°의 ~48%는 기울기 방향의 운: 한쪽 방향 100%, 반대 0%.
  - **reset 버그:** gear를 쥔 채 시작하는 env에서, 이전 episode가 다른 각도로 쥔 채 끝나면 PhysX 손가락-gear 접촉이 남아 새 gear를 걷어참. 60° 다음 0° episode가 step 5에 51°. 스크립트 삽입 96.9 → 67.6%. 연속 실행한 첫 강건성 sweep이 이 때문에 틀렸음 → 조건마다 새 프로세스로 재실행.
  - 보고된 숫자는 영향 없음(모두 첫 episode 평가). CarryFix 환경은 reset에서 gripper를 열어 해당 없음. 학습에서도 영향 episode < 1%. 수정 옵션 `refresh_contacts`(리셋 직후 상태 재기록) 추가.
- **넣을 자료:** `experiments/insert_robustness/robustness_medium.png`, `experiments/insert_robustness/robustness_large.png`, `experiments/insert_robustness/robustness_small.png`. reset 버그 재현 영상은 찍어야 함.
- **RL/스크립트 경계:** 같은 시작 상태에서 삽입만 [스크립트] vs [RL] 비교. 개방은 둘 다 [규칙: 자동 release].

## 18. All-RL 삽입: hand-off에서 바로 RL → V0 14.3%, V1 18.4% vs 스크립트 58.1%

- **핵심 메시지:** bridge 없이 hand-off 상태에서 바로 RL 삽입을 학습시키면 V0 14.3%, gripper를 정책에서 뺀 V1도 18.4%로, 같은 seed의 스크립트 파이프라인(58.1%)보다 크게 낮다.
- **본문:**
  - 새 환경 `Place-InsertFromHandoff-Large-V0`. CarryFix3 model_8800의 hand-off 상태 3,409개 기록(학습 2,982 / 평가 427, seed로 분리). 리셋을 이 상태로, gear 자세 관측 추가, action = episode 시작 자세 기준 상대값(관절별 스케일 0.25~1.0 rad; IK로 필요한 관절 이동 측정 후 결정), gear를 세우는 보상, refresh_contacts on. model_3200에서 fine-tune.
  - 결과 (256 envs × 5 seed 42/7/123/1001/2002, end-to-end, 3축 base; V0 = model_5800, V1 = model_5900):

| 손 안 각도 (hand-off) | 스크립트 (bridge + 스크립트 삽입) | all-RL V0 | all-RL V1 |
|---|---|---|---|
| ≤15° | 96.5% | 23.8% | 27.5% |
| 15~30° | 91.1% | 18.1% | 29.7% |
| 30~60° | 32.5% | 14.1% | 11.5% |
| 60°+ | 3.9% | 0.0% | 2.5% |
| **전체** | **58.1%** | **14.3%** | **18.4%** |

  - V1은 5개 seed 모두 V0보다 높음(seed별 16.8~21.5% vs 10.5~18.0%). 개선은 거의 15~30° 구간에서 나옴, 30~60°는 개선 없음.
  - env 안 평가: V1 3 seed 평균 19.5%, held-out 1001/2002 22.3/19.9% (V0: 14.6%, 16.8/12.1%).

  - 학습 3번: ① gear를 못 세움 → 보상 30 → 300, wrist 탐색 std 0.3 rad ② 세우기 학습(7.8%) 후 std 폭주로 0%로 붕괴 ③ entropy 0으로 재개해 13%.
  - env 안 평가(14.5%)와 파이프라인(14.3%)이 같음 → 환경 불일치가 아니라 정책 자체 문제.
- **넣을 자료:** all-RL 성공/실패 영상은 찍어야 함(`experiments/shelf_diag/pipeline_shelf.py --after handoff` + model_5800 또는 V1 model_5900). 표: `experiments/insert_handoff/compare_allrl_vs_scripted.md`, V1 포함 표 `experiments/insert_handoff_v1/compare_v1_v0_scripted.md`. 학습 곡선: `experiments/insert_handoff/progress_table.md` 숫자로 그래프 만들어야 함.
- **RL/스크립트 경계:** 집기+carry [RL] → (bridge 없음) → 삽입 [RL] → 개방 [규칙: 자동 release]. 비교 대상은 bridge [스크립트] + 삽입 [스크립트].

## 19. All-RL이 낮은 이유: 너무 일찍, 덜 정렬된 채로 놓는다 → V1은 release 품질만 개선

- **핵심 메시지:** RL은 hand-off 후 ~55 step 만에 움직이는 중에 창 가장자리에서 놓이고, 스크립트는 ~305 step 동안 완벽히 세운 뒤 놓는다.
- **본문 (5 seed 파이프라인, release 순간 상태):**

| | release된 비율 | release 후 꽂힘 | release 시점 (hand-off 후) | release 때 xy | tilt | gear 속도 |
|---|---|---|---|---|---|---|
| 스크립트 | 69.7% | **99.3%** | ~305 step | **0.06 mm** | **0.5°** | ~0 |
| all-RL V0 | 31.6% | 49.3% | **~55 step** | 2.2~3.3 mm | 5.5~8° | **0.12~0.14 m/s**, ~5 rad/s |
| all-RL V1 | 33.1% | 57.8% | ~56 step | 2.0~2.3 mm | ~7.5° | 0.17~0.22 m/s |

| drop (5 seed, hand-off ~1,075개 중) | gripper 닫힌 채 | release 후 | 합계 |
|---|---|---|---|
| 스크립트 | 2 | 0 | 2 |
| all-RL V0 | 35 | 9 | 44 |
| all-RL V1 | 55 | 19 | 74 |

  - 개방 규칙은 정책 출력이 아님(V0부터 자동 release, 조건은 model_325/3200과 동일). 문제는 정렬 창(4 mm / 10°)의 가장자리를 빠르게 지나갈 때 열리는 것.
  - 나머지 ~70%는 창에 들어가지도 못함: band 위 ~1 cm, 축에서 7~12 mm, 17° 기운 채 hover.
  - V0 drop 44건 중 35건은 gripper가 닫힌 상태에서 발생(일찍 열어서가 아님).
  - **V1 (`Place-InsertFromHandoff-Large-V1`, 최종 model_5900):** gripper를 정책 출력에서 완전히 제외(action 7 → 6), release 품질 보상(중심·수직·정지일수록 큼) 추가, 시도 2의 iteration 4800에서 entropy 0.001로 fine-tune(4.7 h, 8000 iteration).
  - V1 결과: release 후 꽂힘 49% → 58%(축에 조금 더 가까이서 놓음)로 end-to-end 14.3% → **18.4%**. 하지만 release 비율은 31.6% → 33.1%로 그대로(2/3는 여전히 창에 못 들어감), gear는 여전히 움직이며 ~7° 기운 채 놓임, gripper 닫힌 채 drop은 35 → 55건으로 증가(축 근처에서 팔이 더 빠름).
  - 다음: **InsertFromBridge** (스크립트 bridge 끝, 축 위에서 거의 정지한 상태에서 RL 시작) **학습 중**.
- **넣을 자료:** release 순간 xy/tilt 분포 히스토그램(스크립트 vs RL)은 찍어야 함(`experiments/insert_handoff/rel_pipe_stats.py`, `experiments/insert_handoff_v1/diag_v0/*.npz`에서). V1 결과 표는 `experiments/2026-11-29_insert_handoff_v1.md`, `experiments/insert_handoff_v1/progress.log`.
- **RL/스크립트 경계:** 팔 [RL], 개방 [규칙]. 이 슬라이드의 요점은 "개방 규칙은 같고, 그 규칙에 맞추는 팔 움직임의 정밀도가 다르다".

---

## 20. 현재 상태 정리: 무엇이 RL이고 무엇이 스크립트인가

- **핵심 메시지:** 지금 최고 파이프라인은 "RL 집기+carry + 스크립트 bridge/삽입"이고, 삽입을 RL로 바꾸면 아직 크게 손해다(V1도 18.4% vs 58.1%).
- **본문 (표):**

| gear | 집기+carry | bridge | 삽입 | end-to-end |
|---|---|---|---|---|
| large | [RL] CarryFix3 model_8800 | [스크립트] | [스크립트] | **56.0%** (3 seed, CF3 문서) / **58.1%** (3축 base, 5 seed) |
| large | [RL] model_8800 | 없음 | [RL] InsertFromHandoff V0 model_5800 | 14.3% |
| large | [RL] model_8800 | 없음 | [RL] InsertFromHandoff V1 model_5900 (gripper 정책에서 제외) | **18.4%** |
| large | [RL] model_8800 | [스크립트] | [RL] InsertFromBridge V0 (model_3200에서 fine-tune) | 학습 중 |
| large | [RL] CarryFix model_5700 | [스크립트] | [RL] model_3200 (low-start용) | 5.0% |
| medium | [RL] CarryFix model_4600 | [스크립트] | [스크립트] | 35.5% |
| small | [RL] CarryFix model_6500 | [스크립트] | [스크립트] + 0.5 s 개방 | 24.5% |
| 삽입만 | (low-start: 쥔 채 시작) | — | [RL] model_325 / 3200 / 200 | 98 / 100 / 100% |

  - 56.0%와 58.1%는 seed 수와 평가 장면(3축 base)이 달라서 생긴 차이.
- **넣을 자료:** 표만. (선택) gear별 대표 성공 영상 3개 나란히: large는 찍어야 함(model_8800), small은 `final_videos/small_carry/1_SUCCESS_pipeline_small_carryfix_model6500_envs45-15-41-9_seed42.mp4`, medium CarryFix는 찍어야 함.
- **RL/스크립트 경계:** 표 열이 곧 경계.

## 21. 다음 단계와 12/7 목표

- **핵심 메시지:** 12/7까지 "RL-only"와 "cuRobo 이동 하이브리드"를 gear 3개 단독 + 3개 순서대로 같은 조건으로 비교한다.
- **본문:**
  - **비교할 두 방식**
    - RL-only: 집기+carry [RL] → 삽입 [RL] (all-RL 삽입 V1 결과를 출발점으로).
    - cuRobo 하이브리드: 이동(pre-grasp 접근, shelf 1 → shelf 2 운반) [cuRobo] + 집기/삽입. 수직 집기는 스크립트로 0.4~2°가 이미 확인됨(슬라이드 15).
  - **평가 시나리오:** ① large / medium / small 각각 단독 ② 3개를 한 base에 순서대로(이미 꽂힌 이웃 gear 있음; small은 이웃이 꽂힌 상태에서 100% 확인).
  - **cuRobo 준비 완료(11-28):** sim USD에서 URDF 생성(kinematics 일치: reset 자세 EE (0.7499, 0.0000, 0.3002) vs sim (0.75, 0, 0.30)), 충돌 구 88개, 선반 2개 + 3축 base 장애물. 요청한 9개 경로 모두 계획 성공(0.08~1.9 s). 주의: wrist 3 각도가 2π 차이로 나옴 → sim 관절 범위 확인 필요.
  - **남은 과제:** RL 삽입의 정렬 정밀도(슬라이드 19), RL 집기의 벽 밀기(슬라이드 15), 순서대로 꽂을 때의 이웃 gear 간섭, gear별 집기 정책(small은 여전히 99.6% 넘어뜨림).
  - 일정(안): 12/1~3 V1 마무리 + cuRobo 이동을 sim에서 실행, 12/4~6 3개 순서대로 시나리오 구성과 두 방식 평가, 12/7 비교 결과.
- **넣을 자료:** cuRobo 계획 경로 시각화는 찍어야 함(`experiments/curobo_prep/plan_check.json`의 경로를 sim에서 재생). 두 방식 블록 다이어그램은 직접 그려야 함.
- **RL/스크립트 경계:** RL-only = 이동·집기·삽입 모두 [RL], 개방만 [규칙]. 하이브리드 = 이동 [cuRobo], 집기/삽입은 [RL] 또는 [스크립트](어느 쪽으로 할지가 비교 항목).

---

## 부록 A. 체크포인트 목록 (발표 Q&A용)

| 용도 | 경로 |
|---|---|
| medium 삽입 | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-24_17-23-03_place_lowauto_resume300/model_325.pt` (백업 `~/locked_checkpoints/place_lowstart_medium_model_325/`) |
| medium 삽입, 안정 레시피 | `~/locked_checkpoints/place_lowstart_medium_ent001_model_550/` |
| large 3축 삽입 | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_00-50-51_place_large3ax_scratch/model_3200.pt` |
| small 3축 삽입 | `logs/rsl_rl/shelf_retrieval_ur5/2026-11-26_18-11-10_place_small3ax_scratch/model_200.pt` |
| medium carry (원본) | `~/locked_checkpoints/place_carry_holdorig_model_4123/model_4123.pt` |
| CarryFix large / medium / small | `2026-11-26_21-31-57_carryfix_large/model_5700.pt`, `2026-11-27_01-35-39_carryfix_medium/model_4600.pt`, `2026-11-27_10-26-51_carryfix_small/model_6500.pt` |
| CarryFix2 / 3 (large) | `2026-11-28_10-09-59_carryfix2_large/model_8200.pt`, `2026-11-28_16-59-28_carryfix3_large/model_8800.pt` |
| all-RL 삽입 V0 | `2026-11-29_03-07-07_insert_handoff3/model_5800.pt` |
| all-RL 삽입 V1 | `*_insert_handoff_v1b/` (진행 중, 최종 선택 후 기입) |

## 부록 B. 발표 전에 만들어야 할 자료 체크리스트

1. 파이프라인 3단계 다이어그램(슬라이드 1), RL-only vs 하이브리드 다이어그램(슬라이드 21).
2. medium 해결 단계별 성공률 그래프(슬라이드 5), CarryFix2/3 체크포인트 그래프(슬라이드 13), all-RL 학습 곡선(슬라이드 18).
3. 3축 base 정면 렌더(슬라이드 7).
4. 영상: CarryFix3 model_8800 파이프라인(13, 20), medium CarryFix(12, 20), 천장 앞턱 충돌(14), 벽 밀기 vs 스크립트 수직 집기(15), reset 버그 재현(17), all-RL 성공/실패(18), cuRobo 경로 재생(21).
5. release 순간 xy/tilt 히스토그램, 스크립트 vs RL(슬라이드 19).
6. V1 최종 숫자로 슬라이드 18~20 갱신(11-29 밤 결과).
