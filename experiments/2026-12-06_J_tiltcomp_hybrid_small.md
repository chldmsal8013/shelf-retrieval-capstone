# J: TiltComp insertion for the small hybrid (2026-12-06)

Conditional stage after I (user request 12-04): same gate as I (H's best candidate >= +2.0 points over the large all-RL result adopted before H, 42 / 7 / 123 mean). Env Place-InsertTiltComp-HybridSmall-V0 (`config/ur5/tiltcomp_hybrid_env_cfg.py`) = InsertFromHybrid-Small-V0 + the tilt / axis-distance progress rewards of Place-InsertTiltComp-Large-V0. Start: the adopted small hybrid insertion (E_small_b model_14750, 31.7 %); states: v2 planner cuRobo ends (experiments/hybrid_small/record); LR 2e-5 fixed, up to 6 h. Selection and adoption as the E stages. Script `experiments/day_1206/stage_J.sh`.

**Gate:** skip: 시간 부족으로 미실행 (12-05 재부팅 후 일정 재조정, 사용자 결정)

Stage J skipped for the reason above; the small hybrid stays as adopted (E_small_b model_14750).

