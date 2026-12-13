# 11/30 발표 자료 (사진 / 영상 / 그래프)

규칙: 영상 1920x1080, H.264, 30 fps, 시작·끝 0.5초 정지. 그래프 matplotlib 300 dpi, 숫자는 experiments/ 문서 값.
색: RL 파랑, 스크립트 회색, 규칙 주황, cuRobo 초록. 만든 스크립트: `scripts/` (코드/환경/모델 변경 없음; 파이프라인 렌더는 `scripts/pipe_vid.py` = `experiments/shelf_diag/pipeline_shelf.py` 복사본, 영상 출력만 다름).

| 슬라이드 | 파일 | 설명 | 화면 숫자 출처 |
|---|---|---|---|
| s01 | `s01_pipeline_blocks.png` | 파이프라인 3단계 블록 그림 (RL 파랑 / 스크립트 회색 / 규칙 주황), 58.1% | `experiments/2026-11-28_insert_handoff.md` (scripted 5 seed) |
| s05 | `s05_medium_stage_success.png` | medium 삽입 단계별(노트 83~88) 성공률, 범위 막대 | `experiments/PPT_OUTLINE_1130.md` 슬라이드 5 (노트 섹션 83~88) |
| s10 | `s10_size_comparison_bars.png` | 크기별 묶음 막대: 삽입만 98/100/100 vs medium 집기 전이 21.9/1.6/0.8 vs CarryFix 35.5/46.6/24.5 | `PPT_OUTLINE_1130.md` 슬라이드 10, 12 (`2026-11-26_*`, `2026-11-27_*` 문서) |
| s13 | `s13_carryfix123_success_wallpush.png` | CarryFix 1~3 end-to-end(막대) + 벽 밀기 비율(선). CarryFix 막대 높이는 44.8~46.6 범위의 중간값 | `2026-11-28_carryfix2_large.md`, `2026-11-28_carryfix3_large.md` |
| s17 | `s17_robustness_medium.png`, `s17_robustness_large.png`, `s17_robustness_small.png` | 손 안 기울기 / 축 위치 오차별 스크립트 vs RL 삽입 (다시 그림) | `2026-11-27_insert_robustness.md` |
| s18 | `s18_allrl_bins_scripted_v0_v1.png` | 손 안 기울기 구간별 end-to-end: 스크립트 / V0 / V1 | `2026-11-29_insert_handoff_v1.md`, `insert_handoff_v1/compare_v1_v0_scripted.md` |
| s19 | `s19_release_xy_tilt_hist.png` | release 순간 xy 거리, 기울기 히스토그램: 스크립트 vs V1 | `insert_handoff/pipeline/{scripted,allrl_v1}_s*.pt` (5 seed), `2026-11-29_insert_handoff_v1.md` |
| s21 | `s21_rlonly_vs_hybrid_blocks.png` | RL-only vs 하이브리드 블록 그림 (cuRobo 초록) | 요청 문구 |
| c6 | `c6_curobo_fk_vs_sim.png` | cuRobo FK vs sim 끝단 위치 표 (0.2 mm / ~0.6 mm) | `2026-11-28_curobo_prep.md` |
| s11 | `s11_grasp_sideswipe_slowmo.mp4` | large 집기 (model_4123, seed 42, env 0) 0.25배속 7.4초: 반쯤 닫힌 손가락이 옆으로 쓸며 gear 테두리를 침 | 기존 `final_videos/large_carry_diag/grasp_closeup_large_model4123_seed42.mp4` 잘라 확대 (720p 원본이라 약간 흐림) |
| s11 | `s11_grasp_contact_still.png` | 첫 접촉 순간 정지 이미지 (step 9, 다음 step에 tilt 39°) | 같은 영상 |
| s03 | `s03_axle_original_vs_chamfer.mp4` | 같은 스크립트·같은 시작 자세(seed 1, 4 envs): 원래 Factory large 축(0/4) vs 3축 base 가는 모따기 축(4/4), 7초 | 기존 `large_dev/1_FAIL_*`, `2_SUCCESS_*`; `final_videos/large_dev/README.md` |
| s04~05 | `s05_medium_release_montage.mp4` | medium 삽입 해결 몽타주 29초: ① 기본 자세 전후 ② recentring 바로 놓음 ③ hover 함정 ④ 자동 release model_325 (중앙 / 20 mm 어긋난 시작). 3초짜리 원본은 0.6배속 | 기존 `place_lowstart_1116/1_defaultpose_*`, `2026-11-25_pipeline/3c_*, 3a_*, 4_*`; 숫자 `PPT_OUTLINE_1130.md` 슬라이드 5 |
| s06 | `s06_carry_then_bridge_insert.mp4` | carry(model_4123) → bridge + 스크립트 삽입 이어 붙임, 15초 (뒤 영상 마지막 1초 잘라냄) | 기존 `2026-11-25_pipeline/5_carry_*`, `6_headline_*_closeup`; 21.9/22.7% `PPT_OUTLINE_1130.md` 슬라이드 6 |
| s08 | `s08_large_insert_3way.mp4` | large 3분할: model_100(0/4) / model_3300(10.9%) / model_3200(100%), 각 4 envs, 7초 | 기존 `large_dev/3a,3b,3c`; `final_videos/large_dev/README.md` |
| s09 | `s09_small_insert_3way.mp4` | small 3분할: 3 g 즉시 개방 / 4.9 g + 0.5초 개방(63/63) / model_200(100%), 7초 | 기존 `small_dev/1,3,4`; `PPT_OUTLINE_1130.md` 슬라이드 9 |
| s12 | `s12_carryfix_before_after.mp4` | large 파이프라인 좌우: model_4123(1.6%) vs CarryFix model_5700(46.6%), seed 42, envs 0~3 (gear 시작 거리 4개 모두 같음 = 같은 시작 상태), 13초. 원본 env 0 칸이 검게 나옴(원본 영상 그대로) | 기존 `pipeline_large_small/pipeline_large_mediumCarry4123_*`, `large_carry_diag/pipeline_large_carryfix_model5700_*` |
| s18 | `s18_allrl_v1_success.mp4` | all-RL V1 model_5900 성공 예: hand-off 후 RL 삽입 → 자동 release → 꽂힘 (seed 42, env 1, 0.5배속, 9.4초). 단계 라벨 자동 변경 | 새 렌더 `scripts/pipe_vid.py --after handoff`, CarryFix3 model_8800 carry; 18.4% `2026-11-29_insert_handoff_v1.md` |
| s19 | `s19_allrl_v1_fail_hover.mp4` | all-RL V1 실패 예: 정렬 창 밖(축 위, 기운 채)에서 맴돌다 release 없이 끝남 (seed 42, env 251, 실시간, 12.2초) | 같은 렌더; "2/3 release 못 함" = release 33.1% `2026-11-29_insert_handoff_v1.md` |
| s07 | `s07_3axle_front.png`, `s07_3axle_top.png`, `s07_3axle_oblique.png` | 3축 base에 gear 3개(large/medium/small)가 꽂힌 렌더: 정면 / 위 / 비스듬히, 밝은 회색 바닥, 같은 조명 | 새 렌더 `scripts/render_static.py` (base·gear USD 위치는 `joint_pos_env_cfg.py` 상수) |
| s07 | `s07_3axle_tooth_gap_closeup.png` | 위에서 본 large-medium 톱니 사이 확대 (간격 3.5 mm) | 3.5 mm: `PPT_OUTLINE_1130.md` 슬라이드 7 |
| s07 | `s07_axle_original_vs_chamfer.png` | 원래 Factory large 축 vs 가는 모따기 축, 같은 카메라 각도로 나란히 | 축 치수: `PPT_OUTLINE_1130.md` 슬라이드 3, 7 |
| s01 | `s01_pipeline_cf3_scripted.mp4` | CarryFix3 model_8800 집기+carry → 스크립트 bridge → 스크립트 삽입 → 자동 release 성공 (3축 base, seed 42, env 1, 실시간 9초). 왼쪽 위 단계 라벨이 "집기 + carry [RL]" → "bridge [스크립트]" → "삽입 [스크립트]" → "개방 [규칙]"으로 바뀜 (앞서 요청한 CarryFix3 pipeline 영상과 합침) | 새 렌더 `scripts/pipe_vid.py --after scripted`; 58.1% `2026-11-28_insert_handoff.md` |
| s15 | `s15_gear_trajectories_topdown.png` | 선반 1 바닥을 위에서 본 gear 궤적(들어 올리기 전까지), seed 42 env 64개: RL(model_8800, 파랑)은 중앙값 28 cm 밀어 왼쪽 벽/뒤 구석으로, 스크립트 수직 집기(회색)는 0.2 cm. 두 실행의 gear 시작 위치 차이 0.0 mm (같은 시작 상태) | 새 렌더/기록 `scripts/pipe_vid.py` (TRAJ=1), `scripts/vg_vid.py`; 문서 값 "~30 cm" `2026-11-27_shelf_diag.md` |
| s15 | `s15_rl_vs_vertical_grasp.mp4` | 좌우 비교, 같은 seed 42·같은 gear 시작 위치(env 0)·같은 카메라, 0.5배속 9초: RL(model_8800)은 gear를 ~50 cm 밀어 벽에서 잡고, 스크립트 수직 집기는 제자리(0.2 cm)에서 잡음. 선반 1 오른쪽 벽은 안이 보이도록 렌더에서만 숨김(물리 그대로) | 새 렌더 `scripts/pipe_vid.py`, `scripts/vg_vid.py` (HIDE=ShelfRightWall) |
| c1 | `c1_spheres_front.png`, `c1_spheres_oblique.png` | home 자세 UR5+Robotiq 메시 위에 cuRobo 충돌 구 88개(초록, 반투명) | 구 위치: `scripts/plan_traj.py`가 cuRobo FK로 계산 (`raw/curobo_traj.json`); 88개 `2026-11-28_curobo_prep.md` |
| c1 | `c1_spheres_only.png` | 같은 시점, 로봇 메시 숨기고 충돌 구만 | 같음 |
| c2 | `c2_world_boxes.png` | cuRobo world 박스를 실제 환경 위에 반투명으로: 파랑 = 선반 1(+위층), 초록 = 선반 2, 주황 = 3축 base | 박스: `experiments/curobo_prep/plan_check.json` scene_boxes |
| c3 | `c3_pose_pregrasp.png`, `c3_pose_home.png`, `c3_pose_preinsert.png` | 세 계획 자세에 로봇을 놓은 렌더 + 자세 이름 라벨 (빈손, 그리퍼 열림) | 관절값: `raw/curobo_traj.json` (= plan_check 결과) |
| c4 | `c4_path_home_to_pregrasp_center.mp4`, `c4_path_pregrasp_to_preinsert.mp4`, `c4_path_home_to_preinsert.mp4` | 대표 경로 3개 Isaac Lab 재생, "계획 경로 (빈손, gear 미부착)" 라벨, 0.5배속 | `scripts/plan_traj.py`로 같은 계획을 다시 풀어 궤적 저장(9개 모두 다시 성공), `scripts/curobo_vid.py`로 재생 |
| c4 | `c4_path_pregrasp_center_to_home.mp4`, `c4_path_preinsert_to_home.mp4`, `c4_path_home_to_pregrasp_078_p010.mp4`, `..._078_m010.mp4`, `..._072_p010.mp4`, `..._072_m010.mp4` | 나머지 6개 경로 재생 | 같음 |
| c5 | `c5_paths_3x3.mp4` | 9개 경로 3x3 격자 | 같음 |
| c6 | `c6_curobo_fk_vs_sim.png` | (위 그래프 항목 참고) | `2026-11-28_curobo_prep.md` |

### cuRobo 경로별 접촉 확인 (재생 중 로봇이 선반/base에 닿는지)

방법: 계획된 관절 궤적을 sim에 그대로 써 넣으며(운동학 재생, 물리 step마다) 재생하고, 로봇 렌더 메시에서 뽑은 점들과 실제 장면의 선반 박스·3축 base(AABB, 축 포함) 사이 최소 거리를 계산 (`experiments/shelf_diag/shelf_monitor.py`, 3 mm 이내 = 접촉, 선반 진단과 같은 기준). gear는 선반 1 바닥에 둔 채(빈손), 그리퍼 열림.
**PhysX 접촉 이벤트로도 확인하려 했지만, 양성 대조(gear를 손가락 사이에 넣음)에서도 이벤트가 하나도 안 나와(이 GPU 설정에서 이벤트 미전달) 기하 거리로 판정함.**

| # | 경로 | 접촉 (3 mm 이내) | 그리퍼 최소 거리 | 팔 최소 거리 | 선반 1 바닥 gear 움직임 |
|---|---|---|---|---|---|
| 0 | pre-grasp(중앙) → home | 없음 | 8.5 mm (선반 1 왼쪽 벽) | 40.9 mm (선반 1 왼쪽 벽) | 0.0 mm |
| 1 | home → pre-insert | 없음 | 12.9 mm (3축 base) | 148.3 mm (선반 2 옆벽) | 0.0 mm |
| 2 | pre-insert → home | 없음 | 12.7 mm (3축 base) | 148.4 mm (선반 2 옆벽) | 0.0 mm |
| 3 | home → pre-grasp (0.75, 0.00) | 없음 | 8.1 mm (선반 1 왼쪽 벽) | 40.9 mm | 0.0 mm |
| 4 | home → pre-grasp (0.78, +0.10) | 없음 | **6.6 mm** (선반 1 왼쪽 벽) | 34.8 mm | 0.0 mm |
| 5 | home → pre-grasp (0.78, −0.10) | 없음 | 8.1 mm (선반 1 왼쪽 벽) | 41.9 mm | 0.0 mm |
| 6 | home → pre-grasp (0.72, +0.10) | 없음 | 8.5 mm (선반 1 왼쪽 벽) | 39.3 mm | 0.0 mm |
| 7 | home → pre-grasp (0.72, −0.10) | 없음 | 27.2 mm (선반 1 왼쪽 벽) | 63.2 mm | 0.0 mm |
| 8 | pre-grasp(중앙) → pre-insert | 없음 | 8.5 mm (선반 1 왼쪽 벽) | 65.9 mm | 0.0 mm |

- 9개 모두 접촉 없음. 가장 가까운 곳은 그리퍼가 선반 1 입구 왼쪽 벽 옆을 지날 때 6.6~8.5 mm (cuRobo 계획 activation distance 1 cm보다 조금 안쪽). 원자료: `raw/c4_clearance.json`.
- 한계: 빈손 기준(gear 미부착), 그리퍼 열림 고정, 렌더 메시 기준 거리라 PhysX 충돌 형상과 1~2 mm 차이 가능.
| s17 | `s17_tilt30_scripted_vs_rl.mp4` | large, 손 안 기울기 30°: 스크립트 삽입(꽂힘) vs RL model_3200(기운 채 실패), 같은 seed 42·같은 시작 상태(env 0)·같은 카메라, 7초. 두 조건은 reset 버그를 피하려고 각각 새 프로세스로 실행(64 envs, 4개 중 4개 모두 스크립트 성공·RL 실패) | 새 렌더 `scripts/robust_vid.py` (= `insert_robustness/robust_eval.py` 복사본 + 렌더); 99.6% / 0.0% `2026-11-27_insert_robustness.md` |
| s17 | `s17_reset_bug.mp4` | reset 버그 재현(medium, 스크립트, 한 프로세스에서 60° episode 다음 0° episode): 이전 episode가 gear를 쥔 채 끝나면 다음 0° episode에서 gear가 step 5에 42° 기울어짐. 이 실행에서 0° 성공률 76.6% (새 프로세스는 99.2%) | 새 렌더 `scripts/robust_vid.py --tilts 60 0`; 문서 값(51°, 96.9 → 67.6%) `2026-11-28_reset_check.md`, `2026-11-27_insert_robustness.md` |
| s14 | `s14_ceiling_lip_hit.mp4` | medium CarryFix model_4600이 선반 1을 나오다 gear가 천장 앞턱에 걸려 놓치는 장면 (seed 42, env 40, 0.4배속). 같은 실행 256 env 중 gear-천장 모서리 접촉 후 drop: env 40/129/198/203 | 새 스캔+렌더 `scripts/pipe_vid.py` (shelf monitor 이벤트로 env 선택, `raw/s14_scan.pt`); 35% `2026-11-27_shelf_diag.md` |
| s16 | `s16_pregrasp_then_wallpush.mp4` | 스크립트 IK로 gear 위 10 cm(pre-grasp)까지 간 뒤 RL(model_8800)이 이어받아 다시 gear를 벽으로 밀어 잡는 장면 (seed 42, env 2, 50 step 접근 후 48.6 cm 밀기, 0.5배속). 선반 1 오른쪽 벽은 렌더에서만 숨김 | 새 렌더 `scripts/pipe_vid.py` (PREGRASP_H=0.10); 48.4% / 벽 밀기 92.2% `PPT_OUTLINE_1130.md` 슬라이드 16 |
| s20 | `s20_three_gears_success.mp4` | gear 3개 대표 성공 장면 3분할, 13초: large(CarryFix3 model_8800, seed 42 env 1) / medium(CarryFix model_4600, seed 42 env 1) / small(CarryFix model_6500, 기존 영상 env 45, 카메라 다름) | large·medium 새 렌더 `scripts/pipe_vid.py`, small 기존 `small_carry/1_SUCCESS_*`; 58.1 / 35.5 / 24.5% `PPT_OUTLINE_1130.md` 슬라이드 20 |

## PPT

| 파일 | 내용 |
|---|---|
| `presentation_1130_v1.pptx` | 1차 초안 (13:49 저장). 30장: 본편 21장 + 부록 구분 1장 + 부록 8장. 모든 자료 자리 채워짐 |
| `presentation_1130_final.pptx` | 최종본, 31장. v1 + 20번 "large gear를 쥔 상태의 cuRobo 경로"(c7 영상) 추가, 21번 cuRobo 한계 슬라이드 갱신(똑바로 쥐여준 gear·시작 자세 1개·하강 미계획·거리 기준 검사) |
| `presentation_1130_final_v2.pptx` | 34장 (11-30 v2). final + 16번 "cuRobo: GPU 기반 모션 플래닝"(오른쪽 절반은 GIF 넣을 회색 점선 자리), 17번 "왜 cuRobo인가: 역할 분담", 25번 "다음 주 계획"(12/1~12/7 표 + 우선순위). final·v1 파일은 그대로. 다시 만들기: `python scripts/build_ppt_v2.py <out.pptx>` |

- 16:9, 흰 배경, 글꼴 "맑은 고딕"(이 PC에 없으면 PowerPoint가 있는 PC에서 그대로 표시; 노트·본문 모두 지정), 색: RL 파랑 / 스크립트 회색 / 규칙 주황 / cuRobo 초록. 슬라이드 오른쪽 위 칩이 RL/스크립트/규칙/cuRobo 경계.
- 영상은 pptx 안에 들어 있어 PowerPoint에서 재생됨 (파일 크기 ~90 MB).
- 자료가 없는 자리는 "자료 없음: [파일명]" 회색 상자로 표시되게 만들었음 (현재 0개).
- 다시 만들기: `python scripts/build_ppt.py <out.pptx>` (같은 폴더의 파일을 다시 읽음 → 파일을 바꾸면 그대로 반영).
- 발표자 노트: 슬라이드마다 핵심 숫자, RL/스크립트 경계, 한계, 예상 질문 1개와 답, 끝에 숫자 출처 문서.

## presentation_1130_final_v2.pptx 슬라이드 목록

| 번호 | 제목 |
|---|---|
| 1 | 선반 gear 집기 → 축 삽입: 11/30 진행 보고 |
| 2 | 파이프라인: RL 집기+carry → 스크립트 bridge·삽입 |
| 3 | Medium 삽입 0%의 이유: 원래 축은 안 들어간다 |
| 4 | Medium 삽입 0% → 98%: 놓는 시점은 규칙으로 |
| 5 | 3축 base: gear 3개를 한 base에 |
| 6 | Large / Small 3축 삽입: 둘 다 100% |
| 7 | 크기별 비교: 삽입은 쉽고, 집기+carry가 어렵다 |
| 8 | 왜 무너지나: 옆으로 쓸면서 gear를 세워 잡는다 |
| 9 | CarryFix 전후 (large): 1.6% → 46.6% |
| 10 | CarryFix 1→2→3: 56.0%, 벽 밀기는 그대로 |
| 11 | 벽 밀기 vs 수직 집기 |
| 12 | 삽입 강건성: 스크립트 45°, RL은 10°에서 붕괴 |
| 13 | All-RL 삽입: 18.4% vs 스크립트 58.1% |
| 14 | All-RL이 낮은 이유: 창 가장자리에서 움직이며 놓는다 |
| 15 | 현재 상태: 무엇이 RL이고 무엇이 스크립트인가 |
| 16 | cuRobo: GPU 기반 모션 플래닝 |
| 17 | 왜 cuRobo인가: 역할 분담 |
| 18 | cuRobo 구축 ①: sim USD에서 만든 로봇 모델과 충돌 구 88개 |
| 19 | cuRobo 구축 ②: world 충돌 형상 |
| 20 | cuRobo 계획 경로 (빈손, gear 미부착) |
| 21 | cuRobo: 9개 경로 전체 |
| 22 | large gear를 쥔 상태의 cuRobo 경로 |
| 23 | cuRobo: 현재 한계 |
| 24 | 12/7 목표: RL-only vs cuRobo 하이브리드 |
| 25 | 다음 주 계획 |
| 26 | 부록 |
| 27 | 타임라인 (11-12 ~ 11-29) |
| 28 | 실제 carry와 연결: 7.8% → 스크립트 bridge로 21.9% |
| 29 | 선반 영향: medium gear가 천장 앞턱에 걸림 |
| 30 | pre-grasp에서 시작해도 다시 벽으로 민다 |
| 31 | 삽입 강건성: medium / small |
| 32 | reset 버그: 이전 접촉이 남아 gear를 걷어참 |
| 33 | gear 3개 대표 성공 장면 |
| 34 | 체크포인트 목록 |

## 규칙에서 벗어난 것 / 주의

| 파일 | 내용 |
|---|---|
| `s05_medium_release_montage.mp4` | 29초. 5개 구간(각 5~7초)을 이어 붙인 몽타주라 15초를 넘김. 구간별로 나눠 쓰려면 `scripts/b_existing.py`의 s045를 쪼개면 됨 |
| `s11_*` | 원본이 720p 2x2 타일이라 한 칸(640x360)을 확대 → 약간 흐림 |
| `s12_*` | 원본 영상의 env 0 칸이 검게 나옴(원본 녹화 문제, 그대로 사용) |
| `s15_*`, `s16_*` | 선반 1 안이 보이도록 오른쪽 벽을 렌더에서만 숨김(물리·결과 그대로) |
| `s20_*` | small은 기존 영상이라 카메라가 다름 |
| `s01_*`, `c4_*` | 두 선반이 다 보이도록 로봇 뒤 위쪽 카메라 → 로봇 base 아래쪽이 화면 밖 |
| c4 접촉 확인 | PhysX 접촉 이벤트가 이 GPU 설정에서 전달되지 않아(양성 대조 실패) 렌더 메시 기준 거리(3 mm)로 판정 |
| 앞서 요청한 영상 3개 | CarryFix3 pipeline → `s01_pipeline_cf3_scripted.mp4`, 벽 밀기 vs 수직 집기 → `s15_rl_vs_vertical_grasp.mp4`, all-RL V1 → `s18_allrl_v1_success.mp4` + `s19_allrl_v1_fail_hover.mp4`로 합침 |

## 못 만든 것

없음. 요청 목록 A / B / C / cuRobo c1~c6 모두 만듦.

## 원본 렌더 / 스크립트

- `raw/`: 라벨 없는 원본 렌더(1080p 50 fps), 메타데이터(`*_meta.npz`, 궤적), cuRobo 궤적(`curobo_traj.json`), 접촉 거리(`c4_clearance.json`), 실행 로그.
- `scripts/`: `vtool.py`(라벨·합성·인코딩), `make_graphs.py`, `pipe_vid.py`·`vg_vid.py`·`robust_vid.py`(기존 실험 스크립트의 렌더 복사본, 로직 동일), `render_static.py`, `plan_traj.py`·`curobo_vid.py`(cuRobo), `compose_pipe.py`·`b_existing.py`·`s07_compose.py`·`s11_grasp_slowmo.py`·`s15_compose.py`·`s17_compose.py`·`c_compose.py`, `build_ppt.py`, `gpu_queue.sh`.
- 코드/환경/모델 변경 없음. 학습 중인 작업 없음(InsertFromBridge는 19:00 자동 시작 예약).

## 추가 (11-30 14:15): large gear를 든 cuRobo 경로 데모

| 슬라이드 | 파일 | 설명 | 숫자 출처 |
|---|---|---|---|
| cuRobo (경로/한계 슬라이드 옆) | `c7_curobo_path_with_large_gear.mp4` | 닫힌 그리퍼 + large gear(손 안 0°)를 cuRobo 충돌 모델에 붙여 계획한 경로(gear를 선반 1 밖으로 뺀 자세 → large 축 위 pre-insert)를 Isaac Lab에서 gear를 실제로 쥔 채 재생, 0.5배속 7초, 라벨 "cuRobo 계획 경로 (large gear 부착)" | `experiments/2026-11-30_curobo_gear_attached.md`, `scripts/curobo/out/*.json` |

- 계획: 0.10 s, 61 waypoint, 1.53 s, 관절 경로 3.02 rad, 끝단 경로 0.89 m. 같은 시작에서 gear 없이 계획한 경로와 완전히 같음(관절 차이 < 1e-5 rad): 경로 위에서 gear가 장애물에 가까워지는 곳이 없음(계획 구 기준 gear–3축 base 37.7 mm가 최소).
- 11-28 빈손 경로(pre-grasp 중앙 → pre-insert)와 비교: 그쪽은 선반 1 안(끝단 z 0.30)에서 출발해 끝단 경로 1.12 m, 선반 1 왼쪽 벽 16 mm까지 붙음. 이번 경로는 이미 선반 밖에서 출발해 짧고(0.89 m) 끝단 높이 0.40~0.45 m로 거의 수평 이동.
- cuRobo가 gear를 실제로 장애물로 보는지 대조: gear 가장자리에만 닿는(로봇과는 25 mm 떨어진) 작은 상자를 world에 넣으면 gear를 붙였을 때만 계획 거부, 안 붙이면 계획 성공 → 부착 유효.
- Isaac 재생(PD 추종, 순간이동 없음): 계획 속도(1.5 s)와 0.5배속(3 s) 모두 gear 미끄러짐·낙하 없음(gear–끝단 14.6 → 14.7 mm, 손 안 1.7° 유지). gear 수직 기울기 최대 2.7°는 pre-insert 목표 자세 자체의 기울기. 최소 거리(렌더 메시 기준): gear–3축 base 42.4 mm, 손(그리퍼)–base 26.4 mm, 팔–선반 2 옆벽 101 mm, 3 mm 이내 접촉 없음. 관절 추종 오차 최대 0.27 rad(계획 속도) / 0.14 rad(0.5배속).
